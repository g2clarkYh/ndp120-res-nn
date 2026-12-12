"""Colab CPU multiprocessing shard builder (resumable .shd.zst) & PyTorch Dataset loaders."""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import tarfile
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
    load_compressed_shard_bytes,
    read_shard_header,
    read_shard_header_bytes,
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
SHARDS_TAR_FILENAME = "shards.tar"
MMAP_META_FILENAME = "mmap_meta.json"
MMAP_META_VERSION = 1
MMAP_CHUNK_CLIPS = 16            # ~6.2 MB sequential NVMe read across arrays (>90% peak NVMe throughput)
MMAP_POOL_BATCH_MULT = 8         # bounded mixing buffer = 8 * batch_size clips (~0.4-1.6 GB RAM)
RING_WINDOW_SHARDS = 8           # bounded ~312 MB RAM ring window for compressed .shd.zst streaming
DRIVE_FUSE_MAX_THREADS = 2       # gentle concurrency on loose Drive FUSE files to avoid HTTP 429 burst throttling
LOCAL_DECODE_MAX_THREADS = 8
TAR_INFLIGHT_FACTOR = 2          # caps in-memory compressed blobs during shards.tar streaming (<= ~256 MB)
TAR_COPY_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB sequential copy buffer for Drive -> NVMe tar staging
TAR_COPY_EVICT_BYTES = 256 * 1024 * 1024  # evict Linux page cache every 256 MB so large tar staging stays < 1 GB RAM
TAR_HDR_PEEK_BYTES = 4096        # sufficient to parse RSNNSHD1 JSON header (~300 B)
MMAP_FLUSH_EVERY_SHARDS = 16     # flush & evict Linux page cache every ~400 MB so cgroup RAM stays < 2 GB
MMAP_READ_MIN_FREE_RAM_BYTES = 6 * (1024 ** 3)   # keep >=6 GiB free System RAM while caching hot mmap pages in RAM
COLD_EXACT_SCAN_LIMIT = 16       # local directories with <=16 shards scan all headers directly (<5 ms)
PROGRESS_BAR_MIN_ITEMS = 8       # show tqdm when reading/staging enough shards locally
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


def save_shard_index(
    shard_dir: Path | str,
    meta_map: Dict[str, Dict[str, int]],
    *,
    replace: bool = False,
) -> None:
    """Atomically write/merge ``shard_index.json`` (non-fatal if target directory is read-only)."""
    root = Path(shard_dir)
    merged = dict(meta_map) if replace else _read_raw_shard_index(root)
    if not replace:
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


def get_shards_tar_path(shard_dir: Path | str) -> Optional[Path]:
    """Return ``shard_dir/shards.tar`` if a non-empty consolidated TAR bundle exists."""
    p = Path(shard_dir) / SHARDS_TAR_FILENAME
    if p.is_file() and p.stat().st_size > 0:
        return p
    return None


def _is_shard_member_name(name: str) -> bool:
    base = Path(name).name
    return base.startswith("shard_") and (base.endswith(SHARD_SUFFIX) or base.endswith(".npz"))


def load_first_shard_sample(shard_dir: Path | str) -> Dict[str, np.ndarray]:
    """Load the first shard from either loose ``.shd.zst`` files or a consolidated ``shards.tar``."""
    root = Path(shard_dir)
    entries = _scan_shard_entries(root, max_shards=1)
    if entries:
        return load_compressed_shard(entries[0][0])
    tar_path = get_shards_tar_path(root)
    if tar_path is not None:
        with tarfile.open(tar_path, mode="r|") as tf:
            for member in tf:
                if member.isfile() and _is_shard_member_name(member.name):
                    f_obj = tf.extractfile(member)
                    if f_obj is not None:
                        return load_compressed_shard_bytes(f_obj.read(), source_name=member.name)
    raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX}, shard_*.npz, or {SHARDS_TAR_FILENAME} found in {root}")


def _tar_index_records(shard_dir: Path, max_shards: Optional[int] = None) -> Optional[List[Tuple[str, Dict[str, int]]]]:
    raw = _read_raw_shard_index(shard_dir)
    if not raw:
        return None
    items = sorted(
        (name, rec)
        for name, rec in raw.items()
        if isinstance(rec, dict) and int(rec.get("n_clips", 0)) > 0 and int(rec.get("n_frames", 0)) > 0
    )
    if not items:
        return None
    if max_shards is not None:
        items = items[: int(max_shards)]
    return items


def estimate_shard_dataset_sizes(
    shard_dir: Path | str,
    max_shards: Optional[int] = None,
) -> Dict[str, int]:
    """Estimate disk & RAM footprints in O(1) via ``shard_index.json`` / ``shards.tar`` (or 2-shard sample)."""
    root = Path(shard_dir)
    tar_path = get_shards_tar_path(root)
    if tar_path is not None:
        tar_size = int(tar_path.stat().st_size)
        items = _tar_index_records(root, max_shards=max_shards)
        if items is not None:
            comp_bytes = tar_size if max_shards is None else sum(int(r.get("size", 0)) for _, r in items)
            num_clips = sum(int(r["n_clips"]) for _, r in items)
            seq_len = int(items[0][1]["n_frames"])
            num_shards = len(items)
            exact = 1
        else:
            with tarfile.open(tar_path, mode="r|") as tf:
                first_hdr: Dict[str, object] = {}
                first_sz = 1
                for member in tf:
                    if member.isfile() and _is_shard_member_name(member.name):
                        f_obj = tf.extractfile(member)
                        if f_obj is not None:
                            first_hdr = read_shard_header_bytes(f_obj.read(TAR_HDR_PEEK_BYTES), member.name)
                            first_sz = max(1, int(member.size))
                            break
            first_clips = int(first_hdr.get("n_clips", 0))
            seq_len = int(first_hdr.get("n_frames", 250))
            est_shards = max(1, int(round(tar_size / float(first_sz))))
            num_shards = min(est_shards, int(max_shards)) if max_shards is not None else est_shards
            num_clips = first_clips * num_shards
            comp_bytes = tar_size if max_shards is None else first_sz * num_shards
            exact = 0
        ram_bytes = num_clips * seq_len * BYTES_PER_COMPACT_FRAME
        return {
            "compressed_bytes": comp_bytes,
            "ram_bytes": ram_bytes,
            "num_clips": num_clips,
            "seq_len": seq_len,
            "num_shards": num_shards,
            "exact": exact,
        }

    entries = _scan_shard_entries(root, max_shards=max_shards)
    if not entries:
        return {"compressed_bytes": 0, "ram_bytes": 0, "num_clips": 0, "seq_len": 250, "num_shards": 0, "exact": 1}

    comp_bytes = sum(sz for _, sz in entries)
    cached = load_valid_shard_index(root, entries)
    if cached is not None:
        num_clips = sum(int(h["n_clips"]) for h in cached)
        seq_len = int(cached[0]["n_frames"])
        exact = 1
    elif len(entries) <= COLD_EXACT_SCAN_LIMIT and not is_slow_fuse_mount(root):
        hdrs = resolve_shard_headers(root, entries, desc="Index")
        num_clips = sum(int(h["n_clips"]) for h in hdrs)
        seq_len = int(hdrs[0]["n_frames"])
        exact = 1
    else:
        # Cold Drive FUSE fast path: sample only first and last shard (<=2 file opens instead of 2000+)
        first_hdr = read_shard_header(entries[0][0])
        last_hdr = read_shard_header(entries[-1][0]) if len(entries) > 1 else first_hdr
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
) -> Tuple[str, str, int, int, int]:
    shard_idx, out_dir, manifest, clips_per_shard, base_seed, dsp_cfg, synth_cfg, zstd_level = task
    from .synthesizer import SynthClip, synthesize_clip_from_manifest

    shard_path = out_dir / f"shard_{shard_idx:05d}{SHARD_SUFFIX}"
    if is_valid_shard_file(shard_path):
        hdr = read_shard_header(shard_path)
        return (
            "skip",
            shard_path.name,
            int(shard_path.stat().st_size),
            int(hdr.get("n_clips", clips_per_shard)),
            int(hdr.get("n_frames", 250)),
        )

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
    return ("built", shard_path.name, int(shard_path.stat().st_size), int(clips_per_shard), int(n_frames))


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
    meta_map: Dict[str, Dict[str, int]] = {}
    if n_workers == 1 or len(tasks) <= 1:
        iterator = tqdm(tasks, desc=f"Shards->{out_dir.name}") if tqdm is not None else tasks
        for t in iterator:
            tag, name, sz, n_c, n_f = _generate_one_shard(t)
            meta_map[name] = {"size": sz, "n_clips": n_c, "n_frames": n_f}
            built += int(tag == "built")
            skipped += int(tag != "built")
    else:
        with mp.Pool(processes=n_workers, initializer=init_preprocess_worker) as pool:
            it = pool.imap_unordered(_generate_one_shard, tasks)
            if tqdm is not None:
                it = tqdm(it, total=len(tasks), desc=f"Shards->{out_dir.name} ({n_workers}w)")
            for tag, name, sz, n_c, n_f in it:
                meta_map[name] = {"size": sz, "n_clips": n_c, "n_frames": n_f}
                built += int(tag == "built")
                skipped += int(tag != "built")

    if meta_map:
        save_shard_index(out_dir, meta_map)
    return {"built": built, "skipped": skipped, "total": int(num_shards)}


def pack_shards_to_tar(shard_dir: Path | str, delete_loose: bool = False) -> Dict[str, int]:
    """Consolidate loose ``shard_*.shd.zst`` files into one sequential ``shards.tar`` + ``shard_index.json``."""
    root = Path(shard_dir)
    entries = _scan_shard_entries(root)
    tar_path = root / SHARDS_TAR_FILENAME
    if not entries:
        if tar_path.is_file() and tar_path.stat().st_size > 0:
            return {"packed": 0, "tar_bytes": int(tar_path.stat().st_size), "deleted_loose": 0}
        raise FileNotFoundError(f"No loose shard files found in {root}")

    tmp_tar = root / f"{SHARDS_TAR_FILENAME}.{os.getpid()}.tmp"
    meta_map: Dict[str, Dict[str, int]] = {}
    total_src_bytes = 0
    it_ent = tqdm(entries, desc=f"PackTar->{root.name}") if (tqdm is not None and len(entries) > 1) else entries
    try:
        with tarfile.open(tmp_tar, mode="w") as tf:
            for p, sz in it_ent:
                blob = p.read_bytes()
                hdr = read_shard_header_bytes(blob, source_name=p.name)
                info = tarfile.TarInfo(name=p.name)
                info.size = len(blob)
                tf.addfile(info, io.BytesIO(blob))
                meta_map[p.name] = {
                    "size": len(blob),
                    "n_clips": int(hdr.get("n_clips", 0)),
                    "n_frames": int(hdr.get("n_frames", 250)),
                }
                total_src_bytes += len(blob)
        os.replace(tmp_tar, tar_path)
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()

    save_shard_index(root, meta_map, replace=True)
    tar_bytes = int(tar_path.stat().st_size)
    if tar_bytes < total_src_bytes:
        raise RuntimeError(f"TAR verification failed: {tar_bytes} < {total_src_bytes}")

    deleted = 0
    if delete_loose:
        for p, _ in entries:
            if p.exists():
                p.unlink()
                deleted += 1
    return {"packed": len(entries), "tar_bytes": tar_bytes, "deleted_loose": deleted}


def _flush_and_evict_copy_fds(fin_fd: int, fout: Any) -> None:
    fout.flush()
    if hasattr(os, "fdatasync"):
        try:
            os.fdatasync(fout.fileno())
        except OSError:
            pass
    _evict_fd_cache(fout.fileno())
    _evict_fd_cache(fin_fd)


def _copy_file_with_progress(src: Path, dst: Path, desc: str) -> None:
    total = int(src.stat().st_size)
    tmp = dst.parent / f"{dst.name}.{os.getpid()}.tmp"
    pbar = tqdm(total=total, unit="B", unit_scale=True, desc=desc) if (tqdm is not None and total > TAR_COPY_CHUNK_BYTES) else None
    since_evict = 0
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            fin_fd = fin.fileno()
            while True:
                buf = fin.read(TAR_COPY_CHUNK_BYTES)
                if not buf:
                    break
                fout.write(buf)
                since_evict += len(buf)
                if since_evict >= TAR_COPY_EVICT_BYTES:
                    _flush_and_evict_copy_fds(fin_fd, fout)
                    since_evict = 0
                if pbar is not None:
                    pbar.update(len(buf))
            _flush_and_evict_copy_fds(fin_fd, fout)
        os.replace(tmp, dst)
    finally:
        if pbar is not None:
            pbar.close()
        if tmp.exists():
            tmp.unlink()


def sync_shards_to_local_ssd(
    drive_shard_dir: Path,
    local_cache_dir: Path,
    max_shards: Optional[int] = None,
) -> Path:
    """Incrementally mirror ``shards.tar`` (1 Drive open) or loose shards to local NVMe SSD."""
    src = Path(drive_shard_dir)
    dst = Path(local_cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    try:
        if src.resolve() == dst.resolve():
            return dst
    except OSError:
        pass

    src_tar = get_shards_tar_path(src)
    if src_tar is not None and max_shards is None:
        dst_tar = dst / SHARDS_TAR_FILENAME
        if not dst_tar.is_file() or int(dst_tar.stat().st_size) != int(src_tar.stat().st_size):
            _copy_file_with_progress(src_tar, dst_tar, desc=f"StageTar->{dst.name}")
        src_idx = src / SHARD_INDEX_FILENAME
        dst_idx = dst / SHARD_INDEX_FILENAME
        if src_idx.is_file() and (not dst_idx.is_file() or dst_idx.stat().st_size != src_idx.stat().st_size):
            shutil.copy2(src_idx, dst_idx)
        return dst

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
        show_bar = tqdm is not None and (is_slow_fuse_mount(src) or len(to_copy) > PROGRESS_BAR_MIN_ITEMS)
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            it_cp = ex.map(_copy_one, to_copy)
            if show_bar:
                it_cp = tqdm(it_cp, total=len(to_copy), desc=f"StageNVMe->{dst.name}")
            for _ in it_cp:
                pass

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
            exp_sz = int(sp.stat().st_size)
            if not dp.exists() or int(dp.stat().st_size) != exp_sz:
                # Reuse an already-staged copy in sibling local_raw/*/packs before touching Drive FUSE
                local_src = sp
                if local_raw.parent.is_dir():
                    for cand in local_raw.parent.glob(f"*/packs/{sp.name}"):
                        if cand.is_file() and cand != dp and int(cand.stat().st_size) == exp_sz:
                            local_src = cand
                            break
                if local_src != sp:
                    try:
                        os.link(local_src, dp)
                    except OSError:
                        _copy_file_with_progress(local_src, dp, desc=f"CopyLocal->{sp.name}")
                else:
                    _copy_file_with_progress(sp, dp, desc=f"Stage->{sp.name}")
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


def _write_decoded_slice(dst_bufs: Dict[str, np.ndarray], s0: int, d: Dict[str, np.ndarray]) -> int:
    n = int(d["vad"].shape[0])
    s1 = s0 + n
    dst_bufs["erb_q8"][s0:s1] = d["erb_q8"]
    dst_bufs["lf_q8"][s0:s1] = d["lf_q8"]
    dst_bufs["e_c"][s0:s1] = _q13_to_fp16(d["e_c_q13"])
    dst_bufs["s_c"][s0:s1] = _q13_to_fp16(d["s_c_q13"])
    dst_bufs["vad"][s0:s1] = d["vad"]
    dst_bufs["scenario"][s0:s1] = d["scenario"]
    return n


def _plan_buffer_allocation(
    shard_dir: Path,
    max_shards: Optional[int],
) -> Tuple[Optional[Path], List[Tuple[Path, int]], int, int, Optional[List[Dict[str, int]]], int]:
    """Plan buffer allocation using <=2 header opens when cold (ZERO full Index->* scans!)."""
    tar_path = get_shards_tar_path(shard_dir)
    if tar_path is not None:
        items = _tar_index_records(shard_dir, max_shards=max_shards)
        if items is None:
            # 1 single forward pass over shards.tar to build shard_index.json if missing
            meta_map: Dict[str, Dict[str, int]] = {}
            with tarfile.open(tar_path, mode="r|") as tf:
                for member in tf:
                    if not (member.isfile() and _is_shard_member_name(member.name)):
                        continue
                    f_obj = tf.extractfile(member)
                    if f_obj is None:
                        continue
                    hdr = read_shard_header_bytes(f_obj.read(TAR_HDR_PEEK_BYTES), member.name)
                    meta_map[Path(member.name).name] = {
                        "size": int(member.size),
                        "n_clips": int(hdr.get("n_clips", 0)),
                        "n_frames": int(hdr.get("n_frames", 250)),
                    }
            if not meta_map:
                raise FileNotFoundError(f"No shard members inside {tar_path}")
            save_shard_index(shard_dir, meta_map)
            items = _tar_index_records(shard_dir, max_shards=max_shards)
        assert items is not None
        hdrs = [rec for _, rec in items]
        total_clips = sum(int(h["n_clips"]) for h in hdrs)
        n_frames = int(hdrs[0]["n_frames"])
        return tar_path, [], total_clips, n_frames, hdrs, int(hdrs[0]["n_clips"])

    entries = _scan_shard_entries(shard_dir, max_shards=max_shards)
    if not entries:
        raise FileNotFoundError(f"No shard_*{SHARD_SUFFIX}, shard_*.npz, or {SHARDS_TAR_FILENAME} found in {shard_dir}")
    cached = load_valid_shard_index(shard_dir, entries)
    if cached is not None:
        total_clips = sum(int(h["n_clips"]) for h in cached)
        return None, entries, total_clips, int(cached[0]["n_frames"]), cached, int(cached[0]["n_clips"])

    # Cold path: sample ONLY first & last shard headers (<=2 opens!) — never pre-scan all 2000+ files
    first_hdr = read_shard_header(entries[0][0])
    last_hdr = read_shard_header(entries[-1][0]) if len(entries) > 1 else first_hdr
    first_clips = int(first_hdr.get("n_clips", 0))
    last_clips = int(last_hdr.get("n_clips", first_clips))
    n_frames = int(first_hdr.get("n_frames", 250))
    alloc_clips = first_clips * (len(entries) - 1) + last_clips
    return None, entries, alloc_clips, n_frames, None, first_clips


def _populate_from_tar(
    tar_path: Path,
    dst_bufs: Dict[str, np.ndarray],
    hdrs: List[Dict[str, int]],
    decode_threads: int,
    desc: str,
) -> int:
    """Single-handle sequential ``r|`` TAR stream + multi-core in-memory Zstd decode into ``dst_bufs``."""
    n_shards = len(hdrs)
    n_threads = max(1, min(int(decode_threads), n_shards))
    max_inflight = max(2, n_threads * TAR_INFLIGHT_FACTOR)
    pbar = tqdm(total=n_shards, desc=desc) if (tqdm is not None and (is_slow_fuse_mount(tar_path) or n_shards > PROGRESS_BAR_MIN_ITEMS)) else None

    def _decode_job(s0: int, name: str, blob: bytes) -> int:
        d = load_compressed_shard_bytes(blob, source_name=name)
        return _write_decoded_slice(dst_bufs, s0, d)

    pending: deque = deque()
    total_written = 0
    cur_s0 = 0
    seen = 0
    try:
        with ThreadPoolExecutor(max_workers=n_threads) as ex, tarfile.open(tar_path, mode="r|") as tf:
            for member in tf:
                if not (member.isfile() and _is_shard_member_name(member.name)):
                    continue
                if seen >= n_shards:
                    break
                f_obj = tf.extractfile(member)
                if f_obj is None:
                    continue
                blob = f_obj.read()
                exp_n = int(hdrs[seen]["n_clips"])
                pending.append(ex.submit(_decode_job, cur_s0, member.name, blob))
                cur_s0 += exp_n
                seen += 1
                if len(pending) >= max_inflight:
                    total_written += pending.popleft().result()
                    if pbar is not None:
                        pbar.update(1)
            while pending:
                total_written += pending.popleft().result()
                if pbar is not None:
                    pbar.update(1)
    finally:
        if pbar is not None:
            pbar.close()
    return total_written


def _populate_from_loose(
    shard_dir: Path,
    entries: List[Tuple[Path, int]],
    dst_bufs: Dict[str, np.ndarray],
    plan_info: Tuple[Optional[List[Dict[str, int]]], int, int, int],
    desc: str,
) -> int:
    """Single-pass loose-shard decode: zero pre-scan, writes ``shard_index.json`` for free at end."""
    exact_hdrs, first_clips, alloc_clips, decode_threads = plan_info
    n_shards = len(entries)
    slots: List[Tuple[int, int, int, Path, int]] = []
    cur = 0
    for idx, (p, sz) in enumerate(entries):
        cap = int(exact_hdrs[idx]["n_clips"]) if exact_hdrs is not None else (
            (alloc_clips - cur) if idx == n_shards - 1 else first_clips
        )
        slots.append((idx, cur, cap, p, sz))
        cur += cap

    def _load_one(item: Tuple[int, int, int, Path, int]) -> Tuple[int, int, str, int, int, int, Optional[Dict[str, np.ndarray]]]:
        idx, s0, cap, p, sz = item
        d = load_compressed_shard(p)
        actual_n = int(d["vad"].shape[0])
        actual_t = int(d["vad"].shape[1])
        if actual_n <= cap and (s0 + actual_n) <= alloc_clips:
            _write_decoded_slice(dst_bufs, s0, d)
            return idx, s0, p.name, sz, actual_n, actual_t, None
        return idx, s0, p.name, sz, actual_n, actual_t, d

    max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(shard_dir) else int(decode_threads)
    n_threads = max(1, min(max_w, n_shards))
    show_bar = tqdm is not None and (is_slow_fuse_mount(shard_dir) or n_shards > PROGRESS_BAR_MIN_ITEMS)

    results: List[Tuple[int, int, str, int, int, int, Optional[Dict[str, np.ndarray]]]] = []
    if n_threads == 1:
        it_s = tqdm(slots, desc=desc) if show_bar else slots
        for item in it_s:
            results.append(_load_one(item))
    else:
        max_inflight = max(2, n_threads * TAR_INFLIGHT_FACTOR)
        pbar = tqdm(total=n_shards, desc=desc) if show_bar else None
        pending: deque = deque()
        try:
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                for item in slots:
                    pending.append(ex.submit(_load_one, item))
                    if len(pending) >= max_inflight:
                        results.append(pending.popleft().result())
                        if pbar is not None:
                            pbar.update(1)
                while pending:
                    results.append(pending.popleft().result())
                    if pbar is not None:
                        pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()

    results.sort(key=lambda x: x[0])
    meta_map = {name: {"size": sz, "n_clips": n_c, "n_frames": n_f} for _, _, name, sz, n_c, n_f, _ in results}
    if exact_hdrs is None:
        save_shard_index(shard_dir, meta_map)

    # Re-pack cleanly if any unindexed middle shard overflowed its estimated slot; otherwise compact left in-place
    has_overflow = any(ov is not None for *_, ov in results)
    total_actual = sum(n_c for _, _, _, _, n_c, _, _ in results)
    if has_overflow or total_actual > alloc_clips:
        new_bufs: Dict[str, np.ndarray] = {
            k: np.empty((total_actual,) + arr.shape[1:], dtype=arr.dtype)
            for k, arr in dst_bufs.items()
        }
        write_pos = 0
        for _, s0, _, _, n_c, _, overflow_d in results:
            if overflow_d is not None:
                _write_decoded_slice(new_bufs, write_pos, overflow_d)
            else:
                for k in new_bufs:
                    new_bufs[k][write_pos : write_pos + n_c] = dst_bufs[k][s0 : s0 + n_c]
            write_pos += n_c
        dst_bufs.update(new_bufs)
        return write_pos

    write_pos = 0
    for _, s0, _, _, n_c, _, _ in results:
        if write_pos != s0:
            for k in dst_bufs:
                dst_bufs[k][write_pos : write_pos + n_c] = dst_bufs[k][s0 : s0 + n_c]
        write_pos += n_c
    return write_pos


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
        tar_path, entries, alloc_clips, n_frames, exact_hdrs, first_clips = _plan_buffer_allocation(
            self.shard_dir, max_shards
        )
        self.shard_paths = [tar_path] if tar_path is not None else [p for p, _ in entries]
        self.seq_len = n_frames

        bufs: Dict[str, np.ndarray] = {
            name: np.empty(_mmap_field_shape(name, alloc_clips, n_frames, tail), dtype=dt)
            for name, dt, tail in _MMAP_FIELDS
        }
        desc = f"Preload->{self.shard_dir.name}"
        if tar_path is not None:
            assert exact_hdrs is not None
            actual_clips = _populate_from_tar(tar_path, bufs, exact_hdrs, decode_threads, desc)
        else:
            actual_clips = _populate_from_loose(
                self.shard_dir, entries, bufs, (exact_hdrs, first_clips, alloc_clips, decode_threads), desc
            )

        self.erb_q8 = torch.from_numpy(bufs["erb_q8"][:actual_clips])
        self.lf_q8 = torch.from_numpy(bufs["lf_q8"][:actual_clips])
        self.e_c = torch.from_numpy(bufs["e_c"][:actual_clips])
        self.s_c = torch.from_numpy(bufs["s_c"][:actual_clips])
        self.vad = torch.from_numpy(bufs["vad"][:actual_clips])
        self.scenario = torch.from_numpy(bufs["scenario"][:actual_clips])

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


def _is_valid_mmap_cache(mmap_dir: Path, source_sig: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    meta_path = mmap_dir / MMAP_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("version", 0)) != MMAP_META_VERSION:
            return None
        if meta.get("source_shards") != source_sig:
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
        if not p.is_file() or int(p.stat().st_size) < expected:
            return None
    return total_clips, n_frames


def _evict_fd_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _evict_path_cache(path: Path) -> None:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _linux_avail_ram_bytes() -> Optional[int]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def _append_decoded_to_files(files: Dict[str, Any], d: Dict[str, np.ndarray]) -> Tuple[int, int]:
    """Append one decoded shard sequentially to the 6 flat NVMe binary files."""
    files["erb_q8"].write(np.ascontiguousarray(d["erb_q8"], dtype=np.int16).tobytes())
    files["lf_q8"].write(np.ascontiguousarray(d["lf_q8"], dtype=np.int16).tobytes())
    files["e_c"].write(np.ascontiguousarray(_q13_to_fp16(d["e_c_q13"]), dtype=np.float16).tobytes())
    files["s_c"].write(np.ascontiguousarray(_q13_to_fp16(d["s_c_q13"]), dtype=np.float16).tobytes())
    files["vad"].write(np.ascontiguousarray(d["vad"], dtype=np.uint8).tobytes())
    files["scenario"].write(np.ascontiguousarray(d["scenario"], dtype=np.uint8).tobytes())
    return int(d["vad"].shape[0]), int(d["vad"].shape[1])


def _flush_and_evict_files(files: Dict[str, Any]) -> None:
    for f_obj in files.values():
        f_obj.flush()
        try:
            os.fsync(f_obj.fileno())
        except OSError:
            pass
        _evict_fd_cache(f_obj.fileno())


def _stream_tar_to_files(
    tar_path: Path,
    files: Dict[str, Any],
    max_shards: Optional[int],
    decode_threads: int,
    desc: str,
) -> Tuple[int, int, Dict[str, Dict[str, int]]]:
    """Stream ``shards.tar`` -> multi-core Zstd decode -> sequential NVMe write + periodic fadvise."""
    cached_items = _tar_index_records(tar_path.parent, max_shards=max_shards)
    total_hint = len(cached_items) if cached_items is not None else None
    n_threads = max(1, int(decode_threads))
    max_inflight = max(2, n_threads * TAR_INFLIGHT_FACTOR)
    pbar = tqdm(total=total_hint, desc=desc) if (tqdm is not None and (is_slow_fuse_mount(tar_path) or (total_hint or 99) > PROGRESS_BAR_MIN_ITEMS)) else None

    total_clips = 0
    n_frames = 250
    written_shards = 0
    meta_map: Dict[str, Dict[str, int]] = {}
    pending: deque = deque()

    def _drain_one() -> None:
        nonlocal total_clips, n_frames, written_shards
        name, sz, d = pending.popleft().result()
        n_c, n_f = _append_decoded_to_files(files, d)
        total_clips += n_c
        n_frames = n_f
        meta_map[name] = {"size": sz, "n_clips": n_c, "n_frames": n_f}
        written_shards += 1
        if written_shards % MMAP_FLUSH_EVERY_SHARDS == 0:
            _flush_and_evict_files(files)
        if pbar is not None:
            pbar.update(1)

    try:
        with ThreadPoolExecutor(max_workers=n_threads) as ex, tarfile.open(tar_path, mode="r|") as tf:
            seen = 0
            for member in tf:
                if not (member.isfile() and _is_shard_member_name(member.name)):
                    continue
                if max_shards is not None and seen >= int(max_shards):
                    break
                f_obj = tf.extractfile(member)
                if f_obj is None:
                    continue
                blob = f_obj.read()
                m_name = Path(member.name).name
                pending.append(ex.submit(lambda n, s, b: (n, s, load_compressed_shard_bytes(b, n)), m_name, len(blob), blob))
                seen += 1
                if len(pending) >= max_inflight:
                    _drain_one()
            while pending:
                _drain_one()
    finally:
        if pbar is not None:
            pbar.close()
    return total_clips, n_frames, meta_map


def _stream_loose_to_files(
    shard_dir: Path,
    entries: List[Tuple[Path, int]],
    files: Dict[str, Any],
    decode_threads: int,
    desc: str,
) -> Tuple[int, int, Dict[str, Dict[str, int]]]:
    """Bounded-queue loose-shard decode -> sequential NVMe write + periodic fadvise (RAM < 2 GB)."""
    n_shards = len(entries)
    max_w = DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(shard_dir) else int(decode_threads)
    n_threads = max(1, min(max_w, n_shards))
    max_inflight = max(2, n_threads * TAR_INFLIGHT_FACTOR)
    show_bar = tqdm is not None and (is_slow_fuse_mount(shard_dir) or n_shards > PROGRESS_BAR_MIN_ITEMS)
    pbar = tqdm(total=n_shards, desc=desc) if show_bar else None

    total_clips = 0
    n_frames = 250
    written_shards = 0
    meta_map: Dict[str, Dict[str, int]] = {}
    pending: deque = deque()

    def _drain_one() -> None:
        nonlocal total_clips, n_frames, written_shards
        name, sz, d = pending.popleft().result()
        n_c, n_f = _append_decoded_to_files(files, d)
        total_clips += n_c
        n_frames = n_f
        meta_map[name] = {"size": sz, "n_clips": n_c, "n_frames": n_f}
        written_shards += 1
        if written_shards % MMAP_FLUSH_EVERY_SHARDS == 0:
            _flush_and_evict_files(files)
        if pbar is not None:
            pbar.update(1)

    def _load_and_evict(path: Path, s: int) -> Tuple[str, int, Dict[str, np.ndarray]]:
        d = load_compressed_shard(path)
        _evict_path_cache(path)
        return path.name, s, d

    try:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for p, sz in entries:
                pending.append(ex.submit(_load_and_evict, p, sz))
                if len(pending) >= max_inflight:
                    _drain_one()
            while pending:
                _drain_one()
    finally:
        if pbar is not None:
            pbar.close()
    return total_clips, n_frames, meta_map


def _build_mmap_files(
    shard_dir: Path,
    mmap_dir: Path,
    source_sig: Dict[str, Any],
    max_shards: Optional[int],
    decode_threads: int,
) -> Tuple[int, int]:
    """Stream-decode directly to flat local NVMe files using sequential I/O + fadvise (RAM < 2 GB, 0 header scans)."""
    tar_path = get_shards_tar_path(shard_dir)
    entries = [] if tar_path is not None else _scan_shard_entries(shard_dir, max_shards=max_shards)
    if tar_path is None and not entries:
        raise FileNotFoundError(
            f"No shard_*{SHARD_SUFFIX}, shard_*.npz, or {SHARDS_TAR_FILENAME} found in {shard_dir}"
        )
    mmap_dir.mkdir(parents=True, exist_ok=True)
    desc = f"BuildMmap->{mmap_dir.name}"
    files: Dict[str, Any] = {}
    try:
        for name, _, _ in _MMAP_FIELDS:
            files[name] = open(mmap_dir / f"{name}.bin", "wb")
        if tar_path is not None:
            actual_clips, n_frames, meta_map = _stream_tar_to_files(tar_path, files, max_shards, decode_threads, desc)
        else:
            actual_clips, n_frames, meta_map = _stream_loose_to_files(shard_dir, entries, files, decode_threads, desc)
        _flush_and_evict_files(files)
    finally:
        for f_obj in files.values():
            f_obj.close()

    if meta_map:
        save_shard_index(shard_dir, meta_map)

    meta = {
        "version": MMAP_META_VERSION,
        "total_clips": actual_clips,
        "n_frames": n_frames,
        "source_shards": source_sig,
    }
    tmp_meta = mmap_dir / f"{MMAP_META_FILENAME}.{os.getpid()}.tmp"
    tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_meta, mmap_dir / MMAP_META_FILENAME)
    return actual_clips, n_frames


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
        tar_path = get_shards_tar_path(self.shard_dir)
        if tar_path is not None:
            self.shard_paths = [tar_path]
            source_sig: Dict[str, Any] = {
                "__tar__": f"{tar_path.name}:{int(tar_path.stat().st_size)}:{max_shards if max_shards is not None else -1}"
            }
        else:
            entries = _scan_shard_entries(self.shard_dir, max_shards=max_shards)
            if not entries:
                raise FileNotFoundError(
                    f"No shard_*{SHARD_SUFFIX}, shard_*.npz, or {SHARDS_TAR_FILENAME} found in {self.shard_dir}"
                )
            self.shard_paths = [p for p, _ in entries]
            source_sig = {p.name: sz for p, sz in entries}

        cached = _is_valid_mmap_cache(self.mmap_dir, source_sig)
        if cached is None:
            total_clips, n_frames = _build_mmap_files(
                self.shard_dir, self.mmap_dir, source_sig, max_shards, decode_threads
            )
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

    def evict_os_page_cache(self, min_free_bytes: int = 0) -> None:
        """Evict clean mmap page cache unconditionally (min_free_bytes<=0) or tier-by-tier until free RAM >= floor."""
        if min_free_bytes <= 0:
            for name, _, _ in _MMAP_FIELDS:
                _evict_path_cache(self.mmap_dir / f"{name}.bin")
            return
        avail = _linux_avail_ram_bytes()
        if avail is None or avail >= min_free_bytes:
            return
        for name in ("s_c", "e_c", "lf_q8", "erb_q8", "vad", "scenario"):
            _evict_path_cache(self.mmap_dir / f"{name}.bin")
            avail = _linux_avail_ram_bytes()
            if avail is None or avail >= min_free_bytes:
                break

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
        self.ds.evict_os_page_cache(min_free_bytes=MMAP_READ_MIN_FREE_RAM_BYTES)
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
    """Single-process threaded compressed shard loader (supports ``shards.tar`` & loose files, zero pre-scan)."""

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
        self.max_shards = max_shards
        self.tar_path = get_shards_tar_path(self.shard_dir)
        stats = estimate_shard_dataset_sizes(self.shard_dir, max_shards=max_shards)
        if stats["num_shards"] <= 0:
            raise FileNotFoundError(
                f"No shard_*{SHARD_SUFFIX}, shard_*.npz, or {SHARDS_TAR_FILENAME} found in {self.shard_dir}"
            )
        self._entries = [] if self.tar_path is not None else _scan_shard_entries(self.shard_dir, max_shards=max_shards)
        self.shard_paths = [self.tar_path] if self.tar_path is not None else [p for p, _ in self._entries]
        self.total_clips = int(stats["num_clips"])
        self.seq_len = int(stats["seq_len"])
        self._index_exact = bool(stats.get("exact", 0))
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        max_w = (
            max(1, int(decode_threads))
            if self.tar_path is not None
            else (DRIVE_FUSE_MAX_THREADS if is_slow_fuse_mount(self.shard_dir) else max(1, int(decode_threads)))
        )
        self.decode_threads = max(1, min(max_w, max(1, int(stats["num_shards"]))))
        self.window_shards = max(1, int(window_shards))
        self._epoch = 0

    def __len__(self) -> int:
        return (self.total_clips + self.batch_size - 1) // self.batch_size

    @staticmethod
    def _dict_to_tensors(d: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        return {
            "erb_q8": torch.from_numpy(np.ascontiguousarray(d["erb_q8"], dtype=np.int16)),
            "lf_q8": torch.from_numpy(np.ascontiguousarray(d["lf_q8"], dtype=np.int16)),
            "e_c": torch.from_numpy(_q13_to_fp16(d["e_c_q13"])),
            "s_c": torch.from_numpy(_q13_to_fp16(d["s_c_q13"])),
            "vad": torch.from_numpy(np.ascontiguousarray(d["vad"], dtype=np.uint8)),
        }

    def _iter_tar(self) -> Iterator[Dict[str, torch.Tensor]]:
        assert self.tar_path is not None
        carry: Optional[Dict[str, torch.Tensor]] = None
        seen = 0
        with ThreadPoolExecutor(max_workers=self.decode_threads) as ex, tarfile.open(self.tar_path, mode="r|") as tf:
            futs = []
            for member in tf:
                if not (member.isfile() and _is_shard_member_name(member.name)):
                    continue
                if self.max_shards is not None and seen >= int(self.max_shards):
                    break
                f_obj = tf.extractfile(member)
                if f_obj is None:
                    continue
                blob = f_obj.read()
                futs.append(ex.submit(lambda b, n: self._dict_to_tensors(load_compressed_shard_bytes(b, n)), blob, member.name))
                seen += 1
                if len(futs) >= self.window_shards:
                    decoded = [f.result() for f in futs]
                    futs = []
                    win = {k: torch.cat([s[k] for s in decoded], dim=0) for k in _BATCH_TENSOR_KEYS}
                    batches, carry = _yield_window_batches(win, carry, self.batch_size, self.shuffle)
                    for b in batches:
                        yield b
            if futs:
                decoded = [f.result() for f in futs]
                win = {k: torch.cat([s[k] for s in decoded], dim=0) for k in _BATCH_TENSOR_KEYS}
                batches, carry = _yield_window_batches(win, carry, self.batch_size, self.shuffle)
                for b in batches:
                    yield b
        if carry is not None:
            yield carry

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        self._epoch += 1
        if self.tar_path is not None:
            yield from self._iter_tar()
            return

        order = list(self._entries)
        rng = random.Random(self.seed + self._epoch - 1)
        if self.shuffle:
            rng.shuffle(order)

        groups = [order[i : i + self.window_shards] for i in range(0, len(order), self.window_shards)]
        if not groups:
            return

        def _dec_entry(item: Tuple[Path, int]) -> Tuple[str, int, Dict[str, torch.Tensor]]:
            p, sz = item
            return p.name, sz, self._dict_to_tensors(load_compressed_shard(p))

        carry: Optional[Dict[str, torch.Tensor]] = None
        meta_map: Dict[str, Dict[str, int]] = {}
        with ThreadPoolExecutor(max_workers=self.decode_threads) as ex:
            cur_futs = [ex.submit(_dec_entry, item) for item in groups[0]]
            for g_idx in range(len(groups)):
                dec_items = [f.result() for f in cur_futs]
                if g_idx + 1 < len(groups):
                    cur_futs = [ex.submit(_dec_entry, item) for item in groups[g_idx + 1]]
                if not self._index_exact:
                    for name, sz, tens in dec_items:
                        meta_map[name] = {
                            "size": sz,
                            "n_clips": int(tens["vad"].shape[0]),
                            "n_frames": int(tens["vad"].shape[1]),
                        }
                win = {k: torch.cat([t[k] for _, _, t in dec_items], dim=0) for k in _BATCH_TENSOR_KEYS}
                batches, carry = _yield_window_batches(win, carry, self.batch_size, self.shuffle)
                for b in batches:
                    yield b
        if carry is not None:
            yield carry
        if not self._index_exact and meta_map:
            save_shard_index(self.shard_dir, meta_map)
            self._index_exact = True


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
    ap.add_argument("--pack-tar", type=Path, default=None, help="Consolidate loose shards in this dir into shards.tar")
    ap.add_argument("--pack-output-tar", action="store_true", help="Also pack newly built shards into shards.tar")
    ap.add_argument("--delete-loose", action="store_true", help="Delete loose shard files after verifying shards.tar")
    args = ap.parse_args()

    if args.pack_tar is not None:
        rep = pack_shards_to_tar(args.pack_tar, delete_loose=args.delete_loose)
        print(f"[pack-tar done] {rep}")
        return 0
    if args.bench_clips > 0:
        rep = benchmark_cpu_throughput(args.manifest, num_clips=args.bench_clips, workers=args.workers)
        print(json.dumps(rep, indent=2))
        return 0
    if args.manifest is None or args.out_dir is None:
        ap.error("--manifest and --out-dir are required unless --bench-clips > 0 or --pack-tar is given")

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
    if args.pack_output_tar:
        tar_stats = pack_shards_to_tar(args.out_dir, delete_loose=args.delete_loose)
        stats["tar"] = tar_stats  # type: ignore[assignment]
    print(f"[preprocess done] {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
