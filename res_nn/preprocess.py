"""Colab CPU multiprocessing shard builder (resumable .shd.zst) & PyTorch Dataset loaders."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .audio_io import split_virtual_path
from .band_layout import build_erb_layout
from .config import AudioDSPConfig, SynthConfig
from .dsp_frontend import DspFrontEnd
from .hw_profile import init_preprocess_worker, recommend_preprocess_workers
from .shard_codec import (
    ACTIVE_BIN_COUNT,
    MAG_Q13_SCALE,
    SHARD_SUFFIX,
    is_valid_shard_file,
    load_compressed_shard,
    read_shard_header,
    save_compressed_shard,
)
from .synthesizer import SynthClip, synthesize_clip_from_manifest

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    import torch
    from torch.utils.data import Dataset, Sampler
except Exception:
    torch = None
    Dataset = object  # type: ignore
    Sampler = object  # type: ignore


def list_shard_files(shard_dir: Path | str, max_shards: Optional[int] = None) -> List[Path]:
    """List compressed ``shard_*.shd.zst`` files (falling back to legacy ``shard_*.npz``)."""
    root = Path(shard_dir)
    paths = sorted(root.glob(f"shard_*{SHARD_SUFFIX}"))
    if not paths:
        paths = sorted(root.glob("shard_*.npz"))
    if max_shards is not None:
        paths = paths[: int(max_shards)]
    return paths


def estimate_shard_dataset_sizes(
    shard_dir: Path | str,
    max_shards: Optional[int] = None,
) -> Dict[str, int]:
    """Read shard headers (O(N_shards), no decompression) to estimate disk & RAM footprints."""
    paths = list_shard_files(shard_dir, max_shards=max_shards)
    if not paths:
        return {"compressed_bytes": 0, "ram_bytes": 0, "num_clips": 0, "seq_len": 250, "num_shards": 0}
    comp_bytes = 0
    num_clips = 0
    seq_len = 250
    for p in paths:
        comp_bytes += int(p.stat().st_size)
        hdr = read_shard_header(p)
        num_clips += int(hdr.get("n_clips", 0))
        seq_len = int(hdr.get("n_frames", seq_len))
    # Compact RAM layout in InMemoryShardDataset:
    # erb_q8 (int16: 32*4*2=256 B) + lf_q8 (int16: 48*3*2=288 B)
    # + e_c (float16: 254*2=508 B) + s_c (float16: 254*2=508 B) + vad (uint8: 1 B) = 1561 B/frame
    bytes_per_frame = 32 * 4 * 2 + 48 * 3 * 2 + ACTIVE_BIN_COUNT * 2 * 2 + 1
    ram_bytes = num_clips * seq_len * bytes_per_frame
    return {
        "compressed_bytes": comp_bytes,
        "ram_bytes": ram_bytes,
        "num_clips": num_clips,
        "seq_len": seq_len,
        "num_shards": len(paths),
    }


def _generate_one_shard(
    task: Tuple[int, Path, Dict[str, List[str]], int, int, AudioDSPConfig, SynthConfig, int]
) -> str:
    shard_idx, out_dir, manifest, clips_per_shard, base_seed, dsp_cfg, synth_cfg, zstd_level = task
    shard_path = out_dir / f"shard_{shard_idx:05d}{SHARD_SUFFIX}"
    if is_valid_shard_file(shard_path):
        return f"skip:{shard_path.name}"

    rng = np.random.default_rng(base_seed + shard_idx * 10007)
    layout = build_erb_layout(dsp_cfg.sample_rate, dsp_cfg.fft_size)
    fe_2mic = DspFrontEnd(dsp_cfg=dsp_cfg, layout=layout, tdc_mode="online", num_mics=dsp_cfg.num_mics)
    fe_1mic = DspFrontEnd(dsp_cfg=dsp_cfg, layout=layout, tdc_mode="online", num_mics=1)
    short_parts = max(1, min(2, dsp_cfg.kalman_partitions))
    fe_short_2mic = DspFrontEnd(
        dsp_cfg=replace(dsp_cfg, kalman_partitions=short_parts),
        layout=layout,
        tdc_mode="online",
        num_mics=dsp_cfg.num_mics,
    )

    n_samples = int(round(synth_cfg.clip_seconds * dsp_cfg.sample_rate))
    n_frames = (n_samples + dsp_cfg.hop_size - 1) // dsp_cfg.hop_size

    erb_arr = np.empty((clips_per_shard, n_frames, layout.num_bands, 4), dtype=np.int16)
    lf_arr = np.empty((clips_per_shard, n_frames, layout.num_lf_bins, 3), dtype=np.int16)
    e_mag_arr = np.empty((clips_per_shard, n_frames, dsp_cfg.num_freqs), dtype=np.float32)
    s_mag_arr = np.empty((clips_per_shard, n_frames, dsp_cfg.num_freqs), dtype=np.float32)
    vad_arr = np.empty((clips_per_shard, n_frames), dtype=np.uint8)
    scen_arr = np.empty((clips_per_shard,), dtype=np.uint8)

    for i in range(clips_per_shard):
        use_single_mic = bool(float(rng.random()) < synth_cfg.prob_single_mic)
        clip: SynthClip = synthesize_clip_from_manifest(
            manifest, rng, dsp_cfg=dsp_cfg, synth_cfg=synth_cfg, single_mic=use_single_mic
        )
        aec_roll = float(rng.random())
        bypass_aec = aec_roll < (0.5 * synth_cfg.prob_aec_mismatch)
        use_short_aec = (not bypass_aec) and (aec_roll < synth_cfg.prob_aec_mismatch) and (not use_single_mic)
        if use_single_mic:
            fe = fe_1mic.process_clip(
                clip.far, clip.mic_2ch[:, :1], compensate_latency=True, bypass_aec=bypass_aec, synthesize_pcm=False
            )
        elif use_short_aec:
            fe = fe_short_2mic.process_clip(
                clip.far, clip.mic_2ch, compensate_latency=True, bypass_aec=False, synthesize_pcm=False
            )
        else:
            fe = fe_2mic.process_clip(
                clip.far, clip.mic_2ch, compensate_latency=True, bypass_aec=bypass_aec, synthesize_pcm=False
            )
        erb_arr[i] = fe.erb_q8[:n_frames]
        lf_arr[i] = fe.lf_q8[:n_frames]
        e_mag_arr[i] = np.abs(fe.e_sp[:n_frames]).astype(np.float32)
        s_mag_arr[i] = clip.s_early_mag[:n_frames].astype(np.float32)
        vad_arr[i] = clip.vad_label[:n_frames]
        scen_arr[i] = np.uint8(clip.scenario)

    # Encode & compress on fast local temp disk before moving onto Drive FUSE
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f"shard_{shard_idx:05d}_", suffix=SHARD_SUFFIX)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        save_compressed_shard(
            tmp_path,
            erb_q8=erb_arr,
            lf_q8=lf_arr,
            e_mag=e_mag_arr,
            s_mag=s_mag_arr,
            vad=vad_arr,
            scenario=scen_arr,
            level=int(zstd_level),
        )
        shutil.move(str(tmp_path), str(shard_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return f"built:{shard_path.name}"


def build_shards(
    manifest_path: Path,
    out_dir: Path,
    num_shards: int,
    clips_per_shard: int = 64,
    workers: int = 0,
    seed: int = 20261211,
    dsp_cfg: Optional[AudioDSPConfig] = None,
    synth_cfg: Optional[SynthConfig] = None,
    zstd_level: int = 6,
) -> Dict[str, int]:
    """Build ``num_shards`` resumable compressed ``.shd.zst`` feature shards across CPU workers."""
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    scfg = SynthConfig() if synth_cfg is None else synth_cfg
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    tasks = [
        (idx, out_dir, manifest, int(clips_per_shard), int(seed), dcfg, scfg, int(zstd_level))
        for idx in range(int(num_shards))
    ]
    n_workers = recommend_preprocess_workers() if workers <= 0 else max(1, int(workers))

    built = 0
    skipped = 0
    if n_workers == 1 or len(tasks) <= 1:
        iterator = tqdm(tasks, desc=f"Shards->{out_dir.name}") if tqdm is not None else tasks
        for t in iterator:
            res = _generate_one_shard(t)
            if res.startswith("built:"):
                built += 1
            else:
                skipped += 1
    else:
        with mp.Pool(processes=n_workers, initializer=init_preprocess_worker) as pool:
            it = pool.imap_unordered(_generate_one_shard, tasks)
            if tqdm is not None:
                it = tqdm(it, total=len(tasks), desc=f"Shards->{out_dir.name} ({n_workers}w)")
            for res in it:
                if res.startswith("built:"):
                    built += 1
                else:
                    skipped += 1

    return {"built": built, "skipped": skipped, "total": int(num_shards)}


def sync_shards_to_local_ssd(
    drive_shard_dir: Path,
    local_cache_dir: Path,
    max_shards: Optional[int] = None,
) -> Path:
    """Copy Drive shards (``.shd.zst`` or ``.npz``) sequentially to Colab local SSD."""
    src = Path(drive_shard_dir)
    dst = Path(local_cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shards = list_shard_files(src, max_shards=max_shards)
    it = tqdm(shards, desc=f"Cache->{dst.name}") if tqdm is not None else shards
    for sp in it:
        tp = dst / sp.name
        if not tp.exists() or tp.stat().st_size != sp.stat().st_size:
            shutil.copy2(sp, tp)
    return dst


def stage_manifest_audio_to_local(manifest_path: Path, local_raw_dir: Path) -> Path:
    """Copy raw audio files or consolidated ``.pack.zip`` archives referenced by manifest to local SSD."""
    src_manifest = Path(manifest_path)
    manifest = json.loads(src_manifest.read_text(encoding="utf-8"))
    local_raw = Path(local_raw_dir)
    local_raw.mkdir(parents=True, exist_ok=True)

    unique_zips: List[str] = []
    seen_zips = set()
    unique_plain: List[str] = []
    seen_plain = set()

    for key in ("speech_zh", "speech_en", "noise", "music", "farend_extra"):
        for p_str in manifest.get(key, []):
            z_path, member = split_virtual_path(p_str)
            if member is not None:
                if z_path not in seen_zips:
                    seen_zips.add(z_path)
                    unique_zips.append(z_path)
            else:
                if p_str not in seen_plain:
                    seen_plain.add(p_str)
                    unique_plain.append(p_str)

    zip_remap: Dict[str, str] = {}
    if unique_zips:
        pack_dst = local_raw / "packs"
        pack_dst.mkdir(parents=True, exist_ok=True)
        it_z = tqdm(unique_zips, desc=f"StagePacks->{local_raw.name}") if tqdm is not None else unique_zips
        for z_str in it_z:
            sp = Path(z_str)
            dp = pack_dst / sp.name
            if not dp.exists() or dp.stat().st_size != sp.stat().st_size:
                shutil.copy2(sp, dp)
            zip_remap[z_str] = str(dp)

    plain_remap: Dict[str, str] = {}
    if unique_plain:
        common_root = Path(os.path.commonpath(unique_plain))
        it_p = tqdm(unique_plain, desc=f"Stage->{local_raw.name}") if tqdm is not None else unique_plain
        for p_str in it_p:
            sp = Path(p_str)
            try:
                rel = sp.relative_to(common_root)
            except ValueError:
                rel = Path(sp.parent.name) / sp.name
            dp = local_raw / rel
            if not dp.exists() or dp.stat().st_size != sp.stat().st_size:
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)
            plain_remap[p_str] = str(dp)

    def _remap_entry(p_str: str) -> str:
        z_path, member = split_virtual_path(p_str)
        if member is not None:
            return f"{zip_remap.get(z_path, z_path)}::{member}"
        return plain_remap.get(p_str, p_str)

    new_manifest = {
        key: [_remap_entry(p) for p in manifest.get(key, [])]
        for key in ("speech_zh", "speech_en", "noise", "music", "farend_extra")
    }
    out_manifest = local_raw / src_manifest.name
    out_manifest.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    return out_manifest


def _q13_to_fp16(q13: np.ndarray) -> np.ndarray:
    return (q13.astype(np.float32) * (1.0 / float(MAG_Q13_SCALE))).astype(np.float16)


class ShardDataset(Dataset):
    """Memory-friendly PyTorch Dataset over compressed ``.shd.zst`` (or legacy ``.npz``) shards."""

    def __init__(
        self,
        shard_dir: Path | str,
        max_shards: Optional[int] = None,
        max_cached_shards: int = 16,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        paths = list_shard_files(self.shard_dir, max_shards=max_shards)
        if not paths:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = paths
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._index: List[Tuple[int, int]] = []
        self.shard_groups: List[List[int]] = []
        self.seq_len: int = 250
        for s_idx, sp in enumerate(self.shard_paths):
            hdr = read_shard_header(sp)
            n_clips = int(hdr["n_clips"])
            self.seq_len = int(hdr.get("n_frames", self.seq_len))
            start = len(self._index)
            for c_idx in range(n_clips):
                self._index.append((s_idx, c_idx))
            self.shard_groups.append(list(range(start, start + n_clips)))
        self._lru: OrderedDict[int, Dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._index)

    def _load_shard(self, s_idx: int) -> Dict[str, np.ndarray]:
        if s_idx in self._lru:
            self._lru.move_to_end(s_idx)
            return self._lru[s_idx]
        data = load_compressed_shard(self.shard_paths[s_idx])
        self._lru[s_idx] = data
        while len(self._lru) > self.max_cached_shards:
            self._lru.popitem(last=False)
        return data

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required for ShardDataset")
        s_idx, c_idx = self._index[idx]
        d = self._load_shard(s_idx)
        return {
            "erb_q8": torch.from_numpy(np.ascontiguousarray(d["erb_q8"][c_idx], dtype=np.int16)),
            "lf_q8": torch.from_numpy(np.ascontiguousarray(d["lf_q8"][c_idx], dtype=np.int16)),
            "e_c": torch.from_numpy(_q13_to_fp16(d["e_c_q13"][c_idx])),
            "s_c": torch.from_numpy(_q13_to_fp16(d["s_c_q13"][c_idx])),
            "vad": torch.from_numpy(np.ascontiguousarray(d["vad"][c_idx], dtype=np.uint8)),
            "scenario": int(d["scenario"][c_idx]),
        }


class InMemoryShardDataset(Dataset):
    """Zero-I/O RAM-preloaded Dataset using compact int16/float16/uint8 contiguous tensors."""

    def __init__(
        self,
        shard_dir: Path | str,
        max_shards: Optional[int] = None,
        decode_threads: int = 4,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for InMemoryShardDataset")
        self.shard_dir = Path(shard_dir)
        paths = list_shard_files(self.shard_dir, max_shards=max_shards)
        if not paths:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = paths

        headers = [read_shard_header(p) for p in paths]
        total_clips = sum(int(h["n_clips"]) for h in headers)
        n_frames = int(headers[0]["n_frames"])
        self.seq_len = n_frames

        erb_all = np.empty((total_clips, n_frames, 32, 4), dtype=np.int16)
        lf_all = np.empty((total_clips, n_frames, 48, 3), dtype=np.int16)
        ec_all = np.empty((total_clips, n_frames, ACTIVE_BIN_COUNT), dtype=np.float16)
        sc_all = np.empty((total_clips, n_frames, ACTIVE_BIN_COUNT), dtype=np.float16)
        vad_all = np.empty((total_clips, n_frames), dtype=np.uint8)
        scen_all = np.empty((total_clips,), dtype=np.uint8)

        offsets: List[Tuple[int, int, Path]] = []
        cur = 0
        for p, h in zip(paths, headers):
            n = int(h["n_clips"])
            offsets.append((cur, cur + n, p))
            cur += n

        def _load_into(item: Tuple[int, int, Path]) -> None:
            s0, s1, p = item
            d = load_compressed_shard(p)
            erb_all[s0:s1] = d["erb_q8"]
            lf_all[s0:s1] = d["lf_q8"]
            ec_all[s0:s1] = _q13_to_fp16(d["e_c_q13"])
            sc_all[s0:s1] = _q13_to_fp16(d["s_c_q13"])
            vad_all[s0:s1] = d["vad"]
            scen_all[s0:s1] = d["scenario"]

        n_threads = max(1, min(int(decode_threads), len(offsets)))
        if n_threads == 1:
            for item in offsets:
                _load_into(item)
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                list(ex.map(_load_into, offsets))

        self.erb_q8 = torch.from_numpy(erb_all)
        self.lf_q8 = torch.from_numpy(lf_all)
        self.e_c = torch.from_numpy(ec_all)
        self.s_c = torch.from_numpy(sc_all)
        self.vad = torch.from_numpy(vad_all)
        self.scenario = torch.from_numpy(scen_all)

    def __len__(self) -> int:
        return int(self.erb_q8.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "erb_q8": self.erb_q8[idx],
            "lf_q8": self.lf_q8[idx],
            "e_c": self.e_c[idx],
            "s_c": self.s_c[idx],
            "vad": self.vad[idx],
            "scenario": int(self.scenario[idx].item()),
        }


class ShardWindowBatchSampler(Sampler):
    """Shard-windowed batch sampler so each compressed shard is decoded once per epoch."""

    def __init__(
        self,
        dataset: ShardDataset,
        batch_size: int,
        window_shards: int = 8,
        shuffle: bool = True,
        seed: int = 20261211,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.window_shards = max(1, int(window_shards))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        shard_ids = list(range(len(self.dataset.shard_groups)))
        if self.shuffle:
            rng.shuffle(shard_ids)

        for w_start in range(0, len(shard_ids), self.window_shards):
            win_sids = shard_ids[w_start : w_start + self.window_shards]
            pool: List[int] = []
            for sid in win_sids:
                pool.extend(self.dataset.shard_groups[sid])
            if self.shuffle:
                rng.shuffle(pool)
            for b_start in range(0, len(pool), self.batch_size):
                yield pool[b_start : b_start + self.batch_size]


def benchmark_cpu_throughput(
    manifest_path: Optional[Path] = None,
    num_clips: int = 16,
    workers: int = 0,
) -> Dict[str, Any]:
    """Measure real CPU synthesis + DSP front-end throughput (clips/s and hours/hour)."""
    n_workers = recommend_preprocess_workers() if workers <= 0 else max(1, int(workers))
    dcfg = AudioDSPConfig()
    scfg = SynthConfig()
    t0 = time.perf_counter()
    if manifest_path is not None and Path(manifest_path).exists():
        with tempfile.TemporaryDirectory() as td:
            build_shards(
                manifest_path=Path(manifest_path),
                out_dir=Path(td),
                num_shards=1,
                clips_per_shard=num_clips,
                workers=1,
                dsp_cfg=dcfg,
                synth_cfg=scfg,
            )
    else:
        rng = np.random.default_rng(1)
        from .synthesizer import synthesize_clip_from_waveforms

        layout = build_erb_layout(dcfg.sample_rate, dcfg.fft_size)
        fe = DspFrontEnd(dsp_cfg=dcfg, layout=layout, tdc_mode="online", num_mics=dcfg.num_mics)
        n_smp = int(round(scfg.clip_seconds * dcfg.sample_rate))
        near = rng.normal(0.0, 0.1, size=n_smp).astype(np.float32)
        far = rng.normal(0.0, 0.1, size=n_smp).astype(np.float32)
        noise = rng.normal(0.0, 0.05, size=n_smp).astype(np.float32)
        for _ in range(num_clips):
            c = synthesize_clip_from_waveforms(near, far, noise, rng, dsp_cfg=dcfg, synth_cfg=scfg)
            fe.process_clip(c.far, c.mic_2ch, compensate_latency=True)
    elapsed = max(1.0e-6, time.perf_counter() - t0)
    single_cps = float(num_clips) / elapsed
    est_multi_cps = single_cps * max(1.0, n_workers * 0.85)
    est_hours_per_hour = est_multi_cps * scfg.clip_seconds
    return {
        "cpu_cores": n_workers,
        "bench_clips": num_clips,
        "single_core_clips_per_sec": round(single_cps, 2),
        "est_multicore_clips_per_sec": round(est_multi_cps, 2),
        "est_audio_hours_per_wall_hour": round(est_hours_per_hour, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build resumable compressed 2-mic RES-NN shards (.shd.zst) on CPU.")
    ap.add_argument("--manifest", type=Path, required=False, default=None)
    ap.add_argument("--out-dir", type=Path, required=False, default=None)
    ap.add_argument("--hours", type=float, default=80.0, help="Target total audio hours (4 s per clip)")
    ap.add_argument("--clips-per-shard", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0, help="0 = auto CPU cores")
    ap.add_argument("--zstd-level", type=int, default=6, help="Zstandard compression level (1-12)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--stage-local", type=Path, default=None, help="Optional local SSD cache dir for raw audio/packs")
    ap.add_argument("--bench-clips", type=int, default=0, help="Run CPU throughput benchmark instead of full build")
    args = ap.parse_args()

    if args.bench_clips > 0:
        rep = benchmark_cpu_throughput(args.manifest, num_clips=args.bench_clips, workers=args.workers)
        print(json.dumps(rep, indent=2))
        return 0
    if args.manifest is None or args.out_dir is None:
        ap.error("--manifest and --out-dir are required unless --bench-clips > 0")

    manifest_use = (
        stage_manifest_audio_to_local(args.manifest, args.stage_local)
        if args.stage_local is not None
        else args.manifest
    )

    clips_total = max(1, int(round(args.hours * 3600.0 / 4.0)))
    num_shards = max(1, (clips_total + args.clips_per_shard - 1) // args.clips_per_shard)
    stats = build_shards(
        manifest_path=manifest_use,
        out_dir=args.out_dir,
        num_shards=num_shards,
        clips_per_shard=args.clips_per_shard,
        workers=args.workers,
        seed=args.seed,
        zstd_level=args.zstd_level,
    )
    print(f"[preprocess done] {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
