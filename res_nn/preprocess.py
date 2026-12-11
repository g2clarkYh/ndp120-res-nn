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
from .hw_profile import init_preprocess_worker, is_slow_fuse_mount, recommend_preprocess_workers
from .shard_codec import (
    ACTIVE_BIN_COUNT,
    MAG_Q13_SCALE,
    SHARD_SUFFIX,
    is_valid_shard_file,
    load_compressed_shard,
    read_shard_header,
    save_compressed_shard,
)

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


SHARD_INDEX_FILENAME = "shard_index.json"
SHARD_INDEX_VERSION = 1
MMAP_META_FILENAME = "mmap_meta.json"
MMAP_META_VERSION = 1
MMAP_CHUNK_CLIPS = 16            # ~6.2 MB sequential NVMe read across arrays (>90% peak NVMe throughput)
MMAP_POOL_BATCH_MULT = 8         # bounded mixing buffer = 8 * batch_size clips (~0.4-1.6 GB RAM)
RING_WINDOW_SHARDS = 8           # bounded ~312 MB RAM ring window for compressed .shd.zst streaming
DRIVE_FUSE_MAX_THREADS = 4       # prevents Google Drive FUSE RPC throttling
LOCAL_DECODE_MAX_THREADS = 8
COLD_EXACT_SCAN_LIMIT = 16       # directories with <=16 shards scan all headers directly (<5 ms)
PROGRESS_BAR_MIN_ITEMS = 8       # show tqdm when reading/staging enough shards to matter
# Compact RAM layout in InMemoryShardDataset:
# erb_q8 (int16: 32*4*2=256 B) + lf_q8 (int16: 48*3*2=288 B)
# + e_c (float16: 254*2=508 B) + s_c (float16: 254*2=508 B) + vad (uint8: 1 B) = 1561 B/frame
BYTES_PER_COMPACT_FRAME = 32 * 4 * 2 + 48 * 3 * 2 + ACTIVE_BIN_COUNT * 2 * 2 + 1


def _scan_shard_entries(shard_dir: Path | str, max_shards: Optional[int] = None) -> List[Tuple[Path, int]]:
    """Single-pass ``os.scandir`` returning sorted ``(path, size_bytes)`` for ``.shd.zst`` or ``.npz``."""
    root = Path(shard_dir)
    if not root.is_dir():
        return []
    zst_entries: List[Tuple[str, Path, int]] = []
    npz_entries: List[Tuple[str, Path, int]] = []
    with os.scandir(root) as it:
        for entry in it:
            name = entry.name
            if not name.startswith("shard_") or not entry.is_file():
                continue
            if name.endswith(SHARD_SUFFIX):
                zst_entries.append((name, Path(entry.path), int(entry.stat().st_size)))
            elif name.endswith(".npz"):
                npz_entries.append((name, Path(entry.path), int(entry.stat().st_size)))
    chosen = zst_entries if zst_entries else npz_entries
    chosen.sort(key=lambda x: x[0])
    if max_shards is not None:
        chosen = chosen[: int(max_shards)]
    return [(p, sz) for _, p, sz in chosen]


def list_shard_files(shard_dir: Path | str, max_shards: Optional[int] = None) -> List[Path]:
    """List compressed ``shard_*.shd.zst`` files (falling back to legacy ``shard_*.npz``)."""
    return [p for p, _ in _scan_shard_entries(shard_dir, max_shards=max_shards)]


def _read_raw_shard_index(shard_dir: Path) -> Dict[str, Dict[str, int]]:
    idx_path = shard_dir / SHARD_INDEX_FILENAME
    if not idx_path.is_file():
        return {}
    try:
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
        if int(raw.get("version", 0)) != SHARD_INDEX_VERSION:
            return {}
        shards = raw.get("shards")
        return shards if isinstance(shards, dict) else {}
    except Exception:
        return {}


def load_valid_shard_index(
    shard_dir: Path | str,
    entries: List[Tuple[Path, int]],
) -> Optional[List[Dict[str, int]]]:
    """Return ordered metadata from ``shard_index.json`` iff every shard name and byte size matches."""
    if not entries:
        return []
    cached = _read_raw_shard_index(Path(shard_dir))
    if not cached:
        return None
    out: List[Dict[str, int]] = []
    for p, sz in entries:
        rec = cached.get(p.name)
        if not isinstance(rec, dict):
            return None
        if int(rec.get("size", -1)) != sz:
            return None
        n_clips = int(rec.get("n_clips", 0))
        n_frames = int(rec.get("n_frames", 0))
        if n_clips <= 0 or n_frames <= 0:
            return None
        out.append({"size": sz, "n_clips": n_clips, "n_frames": n_frames})
    return out


def save_shard_index(shard_dir: Path | str, meta_map: Dict[str, Dict[str, int]]) -> None:
    """Atomically write/merge ``shard_index.json`` (non-fatal if target directory is read-only)."""
    root = Path(shard_dir)
    merged = _read_raw_shard_index(root)
    merged.update(meta_map)
    payload = {"version": SHARD_INDEX_VERSION, "shards": dict(sorted(merged.items()))}
    idx_path = root / SHARD_INDEX_FILENAME
    tmp_path = root / f"{SHARD_INDEX_FILENAME}.{os.getpid()}.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_path, idx_path)
    except OSError:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def resolve_shard_headers(
    shard_dir: Path | str,
    entries: List[Tuple[Path, int]],
    desc: str = "Index",
) -> List[Dict[str, int]]:
    """Resolve exact ``(size, n_clips, n_frames)`` using ``shard_index.json``, scanning only missing shards."""
    root = Path(shard_dir)
    if not entries:
        return []
    cached_full = load_valid_shard_index(root, entries)
    if cached_full is not None:
        return cached_full

    existing = _read_raw_shard_index(root)
    resolved: Dict[str, Dict[str, int]] = {}
    missing: List[Tuple[Path, int]] = []
    for p, sz in entries:
        rec = existing.get(p.name)
        if isinstance(rec, dict) and int(rec.get("size", -1)) == sz and int(rec.get("n_clips", 0)) > 0:
            resolved[p.name] = {
                "size": sz,
                "n_clips": int(rec["n_clips"]),
                "n_frames": int(rec["n_frames"]),
            }
        else:
            missing.append((p, sz))

    if missing:
        def _read_one(item: Tuple[Path, int]) -> Tuple[str, Dict[str, int]]:
            p, sz = item
            hdr = read_shard_header(p)
            return p.name, {
                "size": sz,
                "n_clips": int(hdr.get("n_clips", 0)),
                "n_frames": int(hdr.get("n_frames", 250)),
            }

        max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(root) else LOCAL_DECODE_MAX_THREADS
        n_threads = max(1, min(max_w, len(missing)))
        if n_threads == 1:
            it_res = (_read_one(item) for item in missing)
            if tqdm is not None and len(missing) > COLD_EXACT_SCAN_LIMIT:
                it_res = tqdm(it_res, total=len(missing), desc=f"{desc}->{root.name}")
            for name, rec in it_res:
                resolved[name] = rec
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                it_res = ex.map(_read_one, missing)
                if tqdm is not None and len(missing) > COLD_EXACT_SCAN_LIMIT:
                    it_res = tqdm(it_res, total=len(missing), desc=f"{desc}->{root.name}")
                for name, rec in it_res:
                    resolved[name] = rec
        save_shard_index(root, resolved)

    return [resolved[p.name] for p, _ in entries]


def estimate_shard_dataset_sizes(
    shard_dir: Path | str,
    max_shards: Optional[int] = None,
) -> Dict[str, int]:
    """Estimate disk & RAM footprints in O(1) via ``shard_index.json`` (or 2-shard sample when cold)."""
    root = Path(shard_dir)
    entries = _scan_shard_entries(root, max_shards=max_shards)
    if not entries:
        return {"compressed_bytes": 0, "ram_bytes": 0, "num_clips": 0, "seq_len": 250, "num_shards": 0, "exact": 1}

    comp_bytes = sum(sz for _, sz in entries)
    cached = load_valid_shard_index(root, entries)
    if cached is not None:
        num_clips = sum(int(h["n_clips"]) for h in cached)
        seq_len = int(cached[0]["n_frames"])
        exact = 1
    elif len(entries) <= COLD_EXACT_SCAN_LIMIT:
        hdrs = resolve_shard_headers(root, entries, desc="Index")
        num_clips = sum(int(h["n_clips"]) for h in hdrs)
        seq_len = int(hdrs[0]["n_frames"])
        exact = 1
    else:
        # Cold Drive FUSE fast path: sample only first and last shard (2 file opens instead of 2000+)
        first_hdr = read_shard_header(entries[0][0])
        last_hdr = read_shard_header(entries[-1][0])
        first_clips = int(first_hdr.get("n_clips", 0))
        last_clips = int(last_hdr.get("n_clips", first_clips))
        num_clips = first_clips * (len(entries) - 1) + last_clips
        seq_len = int(first_hdr.get("n_frames", 250))
        exact = 0

    ram_bytes = num_clips * seq_len * BYTES_PER_COMPACT_FRAME
    return {
        "compressed_bytes": comp_bytes,
        "ram_bytes": ram_bytes,
        "num_clips": num_clips,
        "seq_len": seq_len,
        "num_shards": len(entries),
        "exact": exact,
    }


def _generate_one_shard(
    task: Tuple[int, Path, Dict[str, List[str]], int, int, AudioDSPConfig, SynthConfig, int]
) -> str:
    shard_idx, out_dir, manifest, clips_per_shard, base_seed, dsp_cfg, synth_cfg, zstd_level = task
    from .synthesizer import SynthClip, synthesize_clip_from_manifest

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

    entries = _scan_shard_entries(out_dir)
    if entries:
        resolve_shard_headers(out_dir, entries, desc="Index")
    return {"built": built, "skipped": skipped, "total": int(num_shards)}


def sync_shards_to_local_ssd(
    drive_shard_dir: Path,
    local_cache_dir: Path,
    max_shards: Optional[int] = None,
) -> Path:
    """Incrementally mirror shards to local NVMe SSD with bounded concurrency and atomic writes."""
    src = Path(drive_shard_dir)
    dst = Path(local_cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    src_entries = _scan_shard_entries(src, max_shards=max_shards)
    dst_sizes = {p.name: sz for p, sz in _scan_shard_entries(dst)}
    to_copy = [(sp, sz) for sp, sz in src_entries if dst_sizes.get(sp.name, -1) != sz]

    if to_copy:
        def _copy_one(item: Tuple[Path, int]) -> int:
            sp, sz = item
            tp = dst / sp.name
            tmp = dst / f"{sp.name}.tmp"
            shutil.copy2(sp, tmp)
            os.replace(tmp, tp)
            return sz

        n_threads = max(1, min(DRIVE_FUSE_MAX_THREADS, len(to_copy)))
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            it_cp = ex.map(_copy_one, to_copy)
            if tqdm is not None and len(to_copy) > PROGRESS_BAR_MIN_ITEMS:
                it_cp = tqdm(it_cp, total=len(to_copy), desc=f"StageNVMe->{dst.name}")
            for _ in it_cp:
                pass

    # Reuse source shard_index.json if valid; otherwise index on fast local NVMe and write back to source
    dst_entries = _scan_shard_entries(dst, max_shards=max_shards)
    src_idx = src / SHARD_INDEX_FILENAME
    dst_idx = dst / SHARD_INDEX_FILENAME
    if src_idx.is_file() and load_valid_shard_index(src, src_entries) is not None:
        if not dst_idx.is_file() or dst_idx.stat().st_size != src_idx.stat().st_size:
            shutil.copy2(src_idx, dst_idx)
    elif dst_entries:
        hdrs = resolve_shard_headers(dst, dst_entries, desc="IndexNVMe")
        meta_map = {p.name: rec for (p, _), rec in zip(dst_entries, hdrs)}
        save_shard_index(src, meta_map)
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
        entries = _scan_shard_entries(self.shard_dir, max_shards=max_shards)
        if not entries:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = [p for p, _ in entries]
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._index: List[Tuple[int, int]] = []
        self.shard_groups: List[List[int]] = []
        headers = resolve_shard_headers(self.shard_dir, entries, desc="Index")
        self.seq_len: int = int(headers[0]["n_frames"])
        for s_idx, hdr in enumerate(headers):
            n_clips = int(hdr["n_clips"])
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
        entries = _scan_shard_entries(self.shard_dir, max_shards=max_shards)
        if not entries:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = [p for p, _ in entries]

        headers = resolve_shard_headers(self.shard_dir, entries, desc="Index")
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
        for (p, _), h in zip(entries, headers):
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

        max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(self.shard_dir) else int(decode_threads)
        n_threads = max(1, min(max_w, len(offsets)))
        show_bar = tqdm is not None and len(offsets) > PROGRESS_BAR_MIN_ITEMS
        if n_threads == 1:
            it_off = tqdm(offsets, desc=f"Preload->{self.shard_dir.name}") if show_bar else offsets
            for item in it_off:
                _load_into(item)
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                it_res = ex.map(_load_into, offsets)
                if show_bar:
                    it_res = tqdm(it_res, total=len(offsets), desc=f"Preload->{self.shard_dir.name}")
                for _ in it_res:
                    pass

        self.erb_q8 = torch.from_numpy(erb_all)
        self.lf_q8 = torch.from_numpy(lf_all)
        self.e_c = torch.from_numpy(ec_all)
        self.s_c = torch.from_numpy(sc_all)
        self.vad = torch.from_numpy(vad_all)
        self.scenario = torch.from_numpy(scen_all)

    def to_device(self, device: torch.device) -> "InMemoryShardDataset":
        """Move compact int16/float16/uint8 dataset tensors onto ``device`` (e.g. GPU VRAM)."""
        self.erb_q8 = self.erb_q8.to(device)
        self.lf_q8 = self.lf_q8.to(device)
        self.e_c = self.e_c.to(device)
        self.s_c = self.s_c.to(device)
        self.vad = self.vad.to(device)
        return self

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


_MMAP_FIELDS: Tuple[Tuple[str, np.dtype, Tuple[int, ...]], ...] = (
    ("erb_q8", np.dtype(np.int16), (32, 4)),
    ("lf_q8", np.dtype(np.int16), (48, 3)),
    ("e_c", np.dtype(np.float16), (ACTIVE_BIN_COUNT,)),
    ("s_c", np.dtype(np.float16), (ACTIVE_BIN_COUNT,)),
    ("vad", np.dtype(np.uint8), ()),
    ("scenario", np.dtype(np.uint8), ()),
)
_BATCH_TENSOR_KEYS: Tuple[str, ...] = ("erb_q8", "lf_q8", "e_c", "s_c", "vad")


def _mmap_field_shape(name: str, total_clips: int, n_frames: int, tail: Tuple[int, ...]) -> Tuple[int, ...]:
    if name == "scenario":
        return (total_clips,)
    return (total_clips, n_frames) + tail


def _is_valid_mmap_cache(mmap_dir: Path, source_map: Dict[str, int]) -> Optional[Tuple[int, int]]:
    meta_path = mmap_dir / MMAP_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("version", 0)) != MMAP_META_VERSION:
            return None
        if meta.get("source_shards") != source_map:
            return None
        total_clips = int(meta["total_clips"])
        n_frames = int(meta["n_frames"])
        if total_clips <= 0 or n_frames <= 0:
            return None
    except Exception:
        return None
    for name, dt, tail in _MMAP_FIELDS:
        p = mmap_dir / f"{name}.bin"
        expected = int(np.prod(_mmap_field_shape(name, total_clips, n_frames, tail))) * int(dt.itemsize)
        if not p.is_file() or int(p.stat().st_size) != expected:
            return None
    return total_clips, n_frames


def _build_mmap_files(
    shard_dir: Path,
    mmap_dir: Path,
    entries: List[Tuple[Path, int]],
    decode_threads: int,
) -> Tuple[int, int]:
    """Stream-decode compressed shards once into flat contiguous NVMe binary files."""
    headers = resolve_shard_headers(shard_dir, entries, desc="Index")
    total_clips = sum(int(h["n_clips"]) for h in headers)
    n_frames = int(headers[0]["n_frames"])
    mmap_dir.mkdir(parents=True, exist_ok=True)

    mm_w: Dict[str, np.memmap] = {}
    for name, dt, tail in _MMAP_FIELDS:
        shape = _mmap_field_shape(name, total_clips, n_frames, tail)
        mm_w[name] = np.memmap(mmap_dir / f"{name}.bin", dtype=dt, mode="w+", shape=shape)

    offsets: List[Tuple[int, int, Path]] = []
    cur = 0
    for (p, _), h in zip(entries, headers):
        n = int(h["n_clips"])
        offsets.append((cur, cur + n, p))
        cur += n

    def _write_one(item: Tuple[int, int, Path]) -> None:
        s0, s1, p = item
        d = load_compressed_shard(p)
        mm_w["erb_q8"][s0:s1] = d["erb_q8"]
        mm_w["lf_q8"][s0:s1] = d["lf_q8"]
        mm_w["e_c"][s0:s1] = _q13_to_fp16(d["e_c_q13"])
        mm_w["s_c"][s0:s1] = _q13_to_fp16(d["s_c_q13"])
        mm_w["vad"][s0:s1] = d["vad"]
        mm_w["scenario"][s0:s1] = d["scenario"]

    max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(shard_dir) else int(decode_threads)
    n_threads = max(1, min(max_w, len(offsets)))
    show_bar = tqdm is not None and len(offsets) > PROGRESS_BAR_MIN_ITEMS
    if n_threads == 1:
        it_off = tqdm(offsets, desc=f"BuildMmap->{mmap_dir.name}") if show_bar else offsets
        for item in it_off:
            _write_one(item)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            it_res = ex.map(_write_one, offsets)
            if show_bar:
                it_res = tqdm(it_res, total=len(offsets), desc=f"BuildMmap->{mmap_dir.name}")
            for _ in it_res:
                pass

    for arr in mm_w.values():
        arr.flush()
    mm_w.clear()

    meta = {
        "version": MMAP_META_VERSION,
        "total_clips": total_clips,
        "n_frames": n_frames,
        "source_shards": {p.name: sz for p, sz in entries},
    }
    tmp_meta = mmap_dir / f"{MMAP_META_FILENAME}.{os.getpid()}.tmp"
    tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_meta, mmap_dir / MMAP_META_FILENAME)
    return total_clips, n_frames


class MmapShardDataset(Dataset):
    """Zero-decompression flat local-NVMe memory-mapped Dataset for <50 GB RAM instances."""

    def __init__(
        self,
        shard_dir: Path | str,
        mmap_dir: Path | str,
        max_shards: Optional[int] = None,
        decode_threads: int = 4,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for MmapShardDataset")
        self.shard_dir = Path(shard_dir)
        self.mmap_dir = Path(mmap_dir)
        entries = _scan_shard_entries(self.shard_dir, max_shards=max_shards)
        if not entries:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = [p for p, _ in entries]

        source_map = {p.name: sz for p, sz in entries}
        cached = _is_valid_mmap_cache(self.mmap_dir, source_map)
        if cached is None:
            total_clips, n_frames = _build_mmap_files(self.shard_dir, self.mmap_dir, entries, decode_threads)
        else:
            total_clips, n_frames = cached
        self.seq_len = n_frames

        # Open with mode="r+" (never written after build) to avoid PyTorch non-writable NumPy warnings
        self._mmaps: Dict[str, np.memmap] = {}
        for name, dt, tail in _MMAP_FIELDS:
            shape = _mmap_field_shape(name, total_clips, n_frames, tail)
            self._mmaps[name] = np.memmap(self.mmap_dir / f"{name}.bin", dtype=dt, mode="r+", shape=shape)

        self.erb_q8 = torch.from_numpy(self._mmaps["erb_q8"])
        self.lf_q8 = torch.from_numpy(self._mmaps["lf_q8"])
        self.e_c = torch.from_numpy(self._mmaps["e_c"])
        self.s_c = torch.from_numpy(self._mmaps["s_c"])
        self.vad = torch.from_numpy(self._mmaps["vad"])
        self.scenario = torch.from_numpy(self._mmaps["scenario"])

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


def _yield_window_batches(
    win: Dict[str, torch.Tensor],
    carry: Optional[Dict[str, torch.Tensor]],
    batch_size: int,
    shuffle: bool,
) -> Tuple[List[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
    """Shuffle a contiguous window in RAM, prepend any carry-over, and emit exact-size batches."""
    win_n = int(win["erb_q8"].shape[0])
    if shuffle and win_n > 1:
        perm = torch.randperm(win_n)
        win = {k: win[k].index_select(0, perm) for k in _BATCH_TENSOR_KEYS}
    if carry is not None:
        win = {k: torch.cat([carry[k], win[k]], dim=0) for k in _BATCH_TENSOR_KEYS}
    total = int(win["erb_q8"].shape[0])
    full_end = (total // batch_size) * batch_size
    batches = [
        {k: win[k][i : i + batch_size] for k in _BATCH_TENSOR_KEYS}
        for i in range(0, full_end, batch_size)
    ]
    next_carry = {k: win[k][full_end:].clone() for k in _BATCH_TENSOR_KEYS} if full_end < total else None
    return batches, next_carry


class ChunkedMmapBatchLoader:
    """Sequential micro-chunk NVMe reader + bounded RAM mixing pool with 1-window background prefetch."""

    def __init__(
        self,
        dataset: MmapShardDataset,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 20261211,
        chunk_clips: int = MMAP_CHUNK_CLIPS,
    ) -> None:
        self.ds = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.chunk_clips = max(1, int(chunk_clips))
        self._epoch = 0

    def __len__(self) -> int:
        return (len(self.ds) + self.batch_size - 1) // self.batch_size

    def _load_macro_window(self, chunks: List[Tuple[int, int]]) -> Dict[str, torch.Tensor]:
        win_n = sum(c1 - c0 for c0, c1 in chunks)
        t_len = self.ds.seq_len
        buf: Dict[str, torch.Tensor] = {
            "erb_q8": torch.empty((win_n, t_len, 32, 4), dtype=torch.int16),
            "lf_q8": torch.empty((win_n, t_len, 48, 3), dtype=torch.int16),
            "e_c": torch.empty((win_n, t_len, ACTIVE_BIN_COUNT), dtype=torch.float16),
            "s_c": torch.empty((win_n, t_len, ACTIVE_BIN_COUNT), dtype=torch.float16),
            "vad": torch.empty((win_n, t_len), dtype=torch.uint8),
        }
        src = {
            "erb_q8": self.ds.erb_q8,
            "lf_q8": self.ds.lf_q8,
            "e_c": self.ds.e_c,
            "s_c": self.ds.s_c,
            "vad": self.ds.vad,
        }
        pos = 0
        for c0, c1 in chunks:
            ln = c1 - c0
            for k in _BATCH_TENSOR_KEYS:
                buf[k][pos : pos + ln].copy_(src[k][c0:c1])
            pos += ln
        return buf

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        n = len(self.ds)
        chunks = [(i, min(i + self.chunk_clips, n)) for i in range(0, n, self.chunk_clips)]
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        if self.shuffle:
            rng.shuffle(chunks)

        pool_clips = max(self.batch_size * 2, self.batch_size * MMAP_POOL_BATCH_MULT)
        pool_chunks = max(1, (pool_clips + self.chunk_clips - 1) // self.chunk_clips)
        macro_groups = [chunks[i : i + pool_chunks] for i in range(0, len(chunks), pool_chunks)]
        if not macro_groups:
            return

        carry: Optional[Dict[str, torch.Tensor]] = None
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self._load_macro_window, macro_groups[0])
            for g_idx in range(len(macro_groups)):
                win = fut.result()
                if g_idx + 1 < len(macro_groups):
                    fut = ex.submit(self._load_macro_window, macro_groups[g_idx + 1])
                batches, carry = _yield_window_batches(win, carry, self.batch_size, self.shuffle)
                for b in batches:
                    yield b
        if carry is not None:
            yield carry


class ShardRingBatchLoader:
    """Single-process threaded compressed shard loader: decodes every shard strictly ONCE per epoch."""

    def __init__(
        self,
        shard_dir: Path | str,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 20261211,
        decode_threads: int = 4,
        max_shards: Optional[int] = None,
        window_shards: int = RING_WINDOW_SHARDS,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for ShardRingBatchLoader")
        self.shard_dir = Path(shard_dir)
        entries = _scan_shard_entries(self.shard_dir, max_shards=max_shards)
        if not entries:
            raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX} or shard_*.npz found in {self.shard_dir}")
        self.shard_paths = [p for p, _ in entries]
        headers = resolve_shard_headers(self.shard_dir, entries, desc="Index")
        self.total_clips = sum(int(h["n_clips"]) for h in headers)
        self.seq_len = int(headers[0]["n_frames"])
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(self.shard_dir) else max(1, int(decode_threads))
        self.decode_threads = max(1, min(max_w, len(self.shard_paths)))
        self.window_shards = max(1, int(window_shards))
        self._epoch = 0

    def __len__(self) -> int:
        return (self.total_clips + self.batch_size - 1) // self.batch_size

    @staticmethod
    def _decode_shard_tensors(path: Path) -> Dict[str, torch.Tensor]:
        d = load_compressed_shard(path)
        return {
            "erb_q8": torch.from_numpy(np.ascontiguousarray(d["erb_q8"], dtype=np.int16)),
            "lf_q8": torch.from_numpy(np.ascontiguousarray(d["lf_q8"], dtype=np.int16)),
            "e_c": torch.from_numpy(_q13_to_fp16(d["e_c_q13"])),
            "s_c": torch.from_numpy(_q13_to_fp16(d["s_c_q13"])),
            "vad": torch.from_numpy(np.ascontiguousarray(d["vad"], dtype=np.uint8)),
        }

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        order = list(self.shard_paths)
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        if self.shuffle:
            rng.shuffle(order)

        groups = [order[i : i + self.window_shards] for i in range(0, len(order), self.window_shards)]
        if not groups:
            return

        carry: Optional[Dict[str, torch.Tensor]] = None
        with ThreadPoolExecutor(max_workers=self.decode_threads) as ex:
            cur_futs = [ex.submit(self._decode_shard_tensors, p) for p in groups[0]]
            for g_idx in range(len(groups)):
                decoded = [f.result() for f in cur_futs]
                if g_idx + 1 < len(groups):
                    cur_futs = [ex.submit(self._decode_shard_tensors, p) for p in groups[g_idx + 1]]
                win = {k: torch.cat([s[k] for s in decoded], dim=0) for k in _BATCH_TENSOR_KEYS}
                batches, carry = _yield_window_batches(win, carry, self.batch_size, self.shuffle)
                for b in batches:
                    yield b
        if carry is not None:
            yield carry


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
