"""Colab CPU multiprocessing shard builder (resumable) & PyTorch ShardDataset loader."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .band_layout import build_erb_layout
from .config import AudioDSPConfig, SynthConfig
from .dsp_frontend import DspFrontEnd
from .synthesizer import SynthClip, synthesize_clip_from_manifest

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    import torch
    from torch.utils.data import Dataset
except Exception:
    torch = None
    Dataset = object  # type: ignore


def _is_valid_shard(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 128:
        return False
    try:
        with np.load(path) as data:
            return all(k in data.files for k in ("erb_q8", "lf_q8", "e_mag", "s_mag", "vad", "scenario"))
    except Exception:
        return False


def _generate_one_shard(task: Tuple[int, Path, Dict[str, List[str]], int, int, AudioDSPConfig, SynthConfig]) -> str:
    shard_idx, out_dir, manifest, clips_per_shard, base_seed, dsp_cfg, synth_cfg = task
    shard_path = out_dir / f"shard_{shard_idx:05d}.npz"
    if _is_valid_shard(shard_path):
        return f"skip:{shard_path.name}"

    rng = np.random.default_rng(base_seed + shard_idx * 10007)
    layout = build_erb_layout(dsp_cfg.sample_rate, dsp_cfg.fft_size)
    frontend = DspFrontEnd(dsp_cfg=dsp_cfg, layout=layout, tdc_mode="online", num_mics=dsp_cfg.num_mics)

    n_samples = int(round(synth_cfg.clip_seconds * dsp_cfg.sample_rate))
    n_frames = (n_samples + dsp_cfg.hop_size - 1) // dsp_cfg.hop_size

    erb_arr = np.empty((clips_per_shard, n_frames, layout.num_bands, 4), dtype=np.int16)
    lf_arr = np.empty((clips_per_shard, n_frames, layout.num_lf_bins, 3), dtype=np.int16)
    e_mag_arr = np.empty((clips_per_shard, n_frames, dsp_cfg.num_freqs), dtype=np.float16)
    s_mag_arr = np.empty((clips_per_shard, n_frames, dsp_cfg.num_freqs), dtype=np.float16)
    vad_arr = np.empty((clips_per_shard, n_frames), dtype=np.uint8)
    scen_arr = np.empty((clips_per_shard,), dtype=np.uint8)

    for i in range(clips_per_shard):
        clip: SynthClip = synthesize_clip_from_manifest(manifest, rng, dsp_cfg=dsp_cfg, synth_cfg=synth_cfg)
        fe = frontend.process_clip(clip.far, clip.mic_2ch, compensate_latency=True)
        erb_arr[i] = fe.erb_q8[:n_frames]
        lf_arr[i] = fe.lf_q8[:n_frames]
        e_mag_arr[i] = np.abs(fe.e_sp[:n_frames]).astype(np.float16)
        s_mag_arr[i] = clip.s_early_mag[:n_frames].astype(np.float16)
        vad_arr[i] = clip.vad_label[:n_frames]
        scen_arr[i] = np.uint8(clip.scenario)

    tmp_path = out_dir / f"shard_{shard_idx:05d}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        erb_q8=erb_arr,
        lf_q8=lf_arr,
        e_mag=e_mag_arr,
        s_mag=s_mag_arr,
        vad=vad_arr,
        scenario=scen_arr,
    )
    os.replace(tmp_path, shard_path)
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
) -> Dict[str, int]:
    """Build ``num_shards`` resumable .npz feature shards across CPU workers."""
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    scfg = SynthConfig() if synth_cfg is None else synth_cfg
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    tasks = [
        (idx, out_dir, manifest, int(clips_per_shard), int(seed), dcfg, scfg)
        for idx in range(int(num_shards))
    ]
    n_workers = max(1, (os.cpu_count() or 1) if workers <= 0 else int(workers))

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
        with mp.Pool(processes=n_workers) as pool:
            it = pool.imap_unordered(_generate_one_shard, tasks)
            if tqdm is not None:
                it = tqdm(it, total=len(tasks), desc=f"Shards->{out_dir.name} ({n_workers}w)")
            for res in it:
                if res.startswith("built:"):
                    built += 1
                else:
                    skipped += 1

    return {"built": built, "skipped": skipped, "total": int(num_shards)}


def sync_shards_to_local_ssd(drive_shard_dir: Path, local_cache_dir: Path) -> Path:
    """Copy Drive .npz shards sequentially to Colab local SSD for fast DataLoader I/O."""
    src = Path(drive_shard_dir)
    dst = Path(local_cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("shard_*.npz"))
    it = tqdm(shards, desc=f"Cache->{dst.name}") if tqdm is not None else shards
    for sp in it:
        tp = dst / sp.name
        if not tp.exists() or tp.stat().st_size != sp.stat().st_size:
            shutil.copy2(sp, tp)
    return dst


class ShardDataset(Dataset):
    """Memory-friendly PyTorch Dataset over compressed ``shard_*.npz`` files."""

    def __init__(self, shard_dir: Path | str, max_shards: Optional[int] = None) -> None:
        self.shard_dir = Path(shard_dir)
        paths = sorted(self.shard_dir.glob("shard_*.npz"))
        if max_shards is not None:
            paths = paths[: int(max_shards)]
        if not paths:
            raise FileNotFoundError(f"No shard_*.npz found in {self.shard_dir}")
        self.shard_paths = paths
        self._index: List[Tuple[int, int]] = []
        for s_idx, sp in enumerate(self.shard_paths):
            with np.load(sp) as d:
                n_clips = int(d["vad"].shape[0])
            for c_idx in range(n_clips):
                self._index.append((s_idx, c_idx))
        self._cache_idx: int = -1
        self._cache_data: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._index)

    def _load_shard(self, s_idx: int) -> Dict[str, np.ndarray]:
        if self._cache_idx != s_idx:
            with np.load(self.shard_paths[s_idx]) as d:
                self._cache_data = {k: d[k] for k in d.files}
            self._cache_idx = s_idx
        return self._cache_data

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required for ShardDataset")
        s_idx, c_idx = self._index[idx]
        d = self._load_shard(s_idx)
        return {
            "erb_q8": torch.from_numpy(d["erb_q8"][c_idx].astype(np.float32)),
            "lf_q8": torch.from_numpy(d["lf_q8"][c_idx].astype(np.float32)),
            "e_mag": torch.from_numpy(d["e_mag"][c_idx].astype(np.float32)),
            "s_mag": torch.from_numpy(d["s_mag"][c_idx].astype(np.float32)),
            "vad": torch.from_numpy(d["vad"][c_idx].astype(np.float32)),
            "scenario": int(d["scenario"][c_idx]),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build resumable 2-mic RES-NN feature shards on CPU.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=80.0, help="Target total audio hours (4 s per clip)")
    ap.add_argument("--clips-per-shard", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0, help="0 = all CPU cores")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    clips_total = max(1, int(round(args.hours * 3600.0 / 4.0)))
    num_shards = max(1, (clips_total + args.clips_per_shard - 1) // args.clips_per_shard)
    stats = build_shards(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        num_shards=num_shards,
        clips_per_shard=args.clips_per_shard,
        workers=args.workers,
        seed=args.seed,
    )
    print(f"[preprocess done] {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
