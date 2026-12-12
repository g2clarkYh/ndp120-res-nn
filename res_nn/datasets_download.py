"""Resumable public bilingual corpus downloader with FLAC ``.pack.zip`` consolidation for Google Drive.

Eliminates Google Drive FUSE 60,000-file bottlenecks and duplicate archive bloat by:
  1. Downloading and extracting archives on fast local scratch disk (``/content/raw_extract_scratch`` on Colab).
  2. Resampling all clips once to 16 kHz mono 16-bit FLAC and packing each corpus into a single
     sequential ``<corpus>.pack.zip`` archive on Google Drive (readable in O(1) via ``pack.zip::member``).
  3. Deleting raw archives and loose scratch files immediately after verification.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import tarfile
import urllib.request
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

from .audio_io import encode_audio_to_flac_bytes, read_audio
from .hw_profile import init_preprocess_worker, recommend_preprocess_workers

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    category: str  # "speech_zh", "speech_en", "speech_en_val", "noise_music", "rirs_noise", "aec_real"
    archive_name: str
    urls: Tuple[str, ...]
    presets: Tuple[str, ...]
    optional: bool = False
    pack_subdirs: Tuple[str, ...] = ()


CORPORA: Tuple[CorpusSpec, ...] = (
    CorpusSpec(
        name="librispeech_dev_clean",
        category="speech_en_val",
        archive_name="dev-clean.tar.gz",
        urls=(
            "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
            "https://www.openslr.org/resources/12/dev-clean.tar.gz",
            "https://openslr.magicdatatech.com/resources/12/dev-clean.tar.gz",
        ),
        presets=("smoke", "standard", "large"),
    ),
    CorpusSpec(
        name="librispeech_train_clean_100",
        category="speech_en",
        archive_name="train-clean-100.tar.gz",
        urls=(
            "https://openslr.elda.org/resources/12/train-clean-100.tar.gz",
            "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
            "https://openslr.magicdatatech.com/resources/12/train-clean-100.tar.gz",
        ),
        presets=("standard", "large"),
    ),
    CorpusSpec(
        name="thchs30",
        category="speech_zh",
        archive_name="data_thchs30.tgz",
        urls=(
            "https://openslr.elda.org/resources/18/data_thchs30.tgz",
            "https://openslr.magicdatatech.com/resources/18/data_thchs30.tgz",
            "https://www.openslr.org/resources/18/data_thchs30.tgz",
        ),
        presets=("standard", "large"),
        pack_subdirs=("data_thchs30/data",),
    ),
    CorpusSpec(
        name="aishell1",
        category="speech_zh",
        archive_name="data_aishell.tgz",
        urls=(
            "https://openslr.elda.org/resources/33/data_aishell.tgz",
            "https://openslr.magicdatatech.com/resources/33/data_aishell.tgz",
            "https://www.openslr.org/resources/33/data_aishell.tgz",
        ),
        presets=("large",),
        pack_subdirs=("data_aishell/wav",),
    ),
    CorpusSpec(
        name="musan",
        category="noise_music",
        archive_name="musan.tar.gz",
        urls=(
            "https://openslr.elda.org/resources/17/musan.tar.gz",
            "https://www.openslr.org/resources/17/musan.tar.gz",
            "https://openslr.magicdatatech.com/resources/17/musan.tar.gz",
        ),
        presets=("standard", "large"),
        pack_subdirs=("musan/noise", "musan/speech", "musan/music"),
    ),
    CorpusSpec(
        name="slr28_rirs_noises",
        category="rirs_noise",
        archive_name="rirs_noises.zip",
        urls=(
            "https://openslr.elda.org/resources/28/rirs_noises.zip",
            "https://www.openslr.org/resources/28/rirs_noises.zip",
            "https://openslr.magicdatatech.com/resources/28/rirs_noises.zip",
        ),
        presets=("smoke", "standard", "large"),
        pack_subdirs=("RIRS_NOISES/pointsource_noises",),
    ),
    CorpusSpec(
        name="aec_challenge_synthetic_farend",
        category="aec_real",
        archive_name="aec_challenge_repo.zip",
        urls=(
            "https://github.com/microsoft/AEC-Challenge/archive/refs/heads/main.zip",
        ),
        presets=("standard", "large"),
        optional=True,
    ),
)


def _download_with_resume(urls: Sequence[str], dst: Path, timeout_s: int = 60) -> Path:
    """Download ``dst`` with HTTP Range resume and automatic mirror fallback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip download] {dst.name} already exists ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst

    part = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None
    for url in urls:
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "ndp120-res-nn-downloader/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                content_len = resp.headers.get("Content-Length")
                total = (int(content_len) + existing) if content_len and content_len.isdigit() else None
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                pbar = (
                    tqdm(total=total, initial=existing, unit="B", unit_scale=True, desc=dst.name)
                    if tqdm is not None
                    else None
                )
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        if pbar is not None:
                            pbar.update(len(chunk))
                if pbar is not None:
                    pbar.close()
            os.replace(part, dst)
            return dst
        except Exception as exc:
            last_err = exc
            print(f"[mirror failed] {url}: {exc}")
    raise RuntimeError(f"All mirrors failed for {dst.name}: {last_err}")


def _extract_archive(archive: Path, out_dir: Path) -> Path:
    """Extract .tar.gz/.tgz/.zip idempotently using a ``.extracted.ok`` sentinel."""
    sentinel = out_dir / ".extracted.ok"
    if sentinel.exists():
        print(f"[skip extract] {out_dir.name} already extracted")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name_l = archive.name.lower()
    print(f"[extracting] {archive.name} -> {out_dir}")
    if name_l.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(out_dir)
    elif name_l.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive}")

    nested_wav_dir = out_dir / "data_aishell" / "wav"
    if nested_wav_dir.is_dir():
        nested_tars = sorted(nested_wav_dir.glob("*.tar.gz"))
        if nested_tars:
            print(f"[extracting] {len(nested_tars)} nested AISHELL-1 speaker archives...")
            for nt in nested_tars:
                with tarfile.open(nt, "r:gz") as tf:
                    tf.extractall(nested_wav_dir)
                nt.unlink()

    sentinel.write_text("ok\n", encoding="utf-8")
    return out_dir


def _collect_audio_files(
    root: Path,
    exts: Tuple[str, ...] = (".wav", ".flac"),
    sub_dirs: Sequence[str] = (),
) -> List[str]:
    if not root.exists():
        return []
    roots = [root / sd for sd in sub_dirs if (root / sd).is_dir()]
    scan_roots = roots if roots else [root]
    found: List[str] = []
    seen_real: set[Path] = set()
    for base in scan_roots:
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            try:
                rp = p.resolve()
            except OSError:
                rp = p
            if rp in seen_real:
                continue
            seen_real.add(rp)
            found.append(str(p))
    found.sort()
    return found


def _encode_one_audio_task(task: Tuple[str, str, int]) -> Optional[Tuple[str, str, bytes]]:
    f_str, rel_posix, sample_rate = task
    try:
        audio, _ = read_audio(f_str, target_sr=sample_rate, mono=True)
        if audio.size < sample_rate // 10:
            return None
        ext, data = encode_audio_to_flac_bytes(audio, sample_rate=sample_rate)
        member = str(Path(rel_posix).with_suffix(ext)).replace("\\", "/")
        return member, ext, data
    except Exception:
        return None


def pack_directory_to_flac_zip(
    src_dir: Path,
    pack_zip_path: Path,
    sample_rate: int = 16000,
    workers: int = 0,
    sub_dirs: Sequence[str] = (),
) -> Path:
    """Resample audio files in ``src_dir`` to 16 kHz mono 16-bit FLAC inside a single ``.pack.zip``."""
    pack_zip_path = Path(pack_zip_path)
    sentinel = pack_zip_path.with_suffix(pack_zip_path.suffix + ".ok")
    if sentinel.exists() and pack_zip_path.exists():
        return pack_zip_path

    pack_zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = _collect_audio_files(src_dir, sub_dirs=sub_dirs)
    tasks = [(f_str, Path(f_str).relative_to(src_dir).as_posix(), int(sample_rate)) for f_str in files]
    n_workers = recommend_preprocess_workers() if workers <= 0 else max(1, int(workers))
    tmp_zip = pack_zip_path.with_suffix(pack_zip_path.suffix + ".tmp")

    # FLAC is already lossless-compressed; use ZIP_STORED for .flac and ZIP_DEFLATED for .wav fallback
    with zipfile.ZipFile(tmp_zip, "w") as zf:
        if n_workers > 1 and len(tasks) >= 16:
            with mp.Pool(processes=n_workers, initializer=init_preprocess_worker) as pool:
                it = pool.imap_unordered(_encode_one_audio_task, tasks, chunksize=16)
                if tqdm is not None:
                    it = tqdm(it, total=len(tasks), desc=f"Pack->{pack_zip_path.name} ({n_workers}w)")
                for res in it:
                    if res is None:
                        continue
                    member, ext, data = res
                    comp = zipfile.ZIP_STORED if ext == ".flac" else zipfile.ZIP_DEFLATED
                    zf.writestr(member, data, compress_type=comp)
        else:
            it_seq = tqdm(tasks, desc=f"Pack->{pack_zip_path.name}") if (tqdm is not None and len(tasks) > 8) else tasks
            for task in it_seq:
                res = _encode_one_audio_task(task)
                if res is None:
                    continue
                member, ext, data = res
                comp = zipfile.ZIP_STORED if ext == ".flac" else zipfile.ZIP_DEFLATED
                zf.writestr(member, data, compress_type=comp)

    os.replace(tmp_zip, pack_zip_path)
    sentinel.write_text("ok\n", encoding="utf-8")
    return pack_zip_path


def _matches_subdir(member_name: str, sub_dir: Optional[str]) -> bool:
    if not sub_dir:
        return True
    norm_name = member_name.replace("\\", "/").lstrip("/").lower()
    norm_sub = sub_dir.replace("\\", "/").strip("/").lower() + "/"
    return norm_name.startswith(norm_sub) or (f"/{norm_sub}" in norm_name)


def _collect_from_pack_zip(
    pack_zip_path: Path,
    filter_substr: Optional[str] = None,
    sub_dir: Optional[str] = None,
) -> List[str]:
    if not pack_zip_path.exists():
        return []
    out: List[str] = []
    with zipfile.ZipFile(pack_zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            nl = name.lower()
            if not nl.endswith((".flac", ".wav")):
                continue
            if not _matches_subdir(name, sub_dir):
                continue
            if filter_substr is not None and filter_substr not in nl:
                continue
            out.append(f"{pack_zip_path}::{name}")
    return out


def _speaker_key(path_str: str) -> str:
    inner = path_str.split("::", 1)[1] if "::" in path_str else path_str
    p = Path(inner)
    # THCHS-30 stores all speakers flat in data_thchs30/data/<spk>_<utt>.wav
    if p.parent.name.lower() == "data" and "thchs30" in path_str.lower() and "_" in p.stem:
        return "thchs30_" + p.stem.split("_", 1)[0]
    return p.parent.name + "_" + hashlib.md5(str(p.parent).encode("utf-8")).hexdigest()[:6]


def build_manifests(raw_root: Path, val_ratio: float = 0.05, seed: int = 20261211) -> Tuple[Path, Path]:
    """Index packed ``.pack.zip`` archives (or extracted loose files) into speaker-disjoint manifests."""
    rng = random.Random(seed)
    packs_dir = raw_root / "packs"

    def _gather(corpus_name: str, sub_dir: Optional[str] = None, substr: Optional[str] = None) -> List[str]:
        pz = packs_dir / f"{corpus_name}.pack.zip"
        if pz.exists():
            return _collect_from_pack_zip(pz, filter_substr=substr, sub_dir=sub_dir)
        base = raw_root / corpus_name
        if sub_dir is not None and (base / sub_dir).is_dir():
            base = base / sub_dir
        files = _collect_audio_files(base)
        if substr is not None:
            files = [f for f in files if substr in f.lower()]
        return files

    speech_zh_all = _gather("thchs30", "data_thchs30/data") + _gather("aishell1", "data_aishell/wav")
    speech_en_train = _gather("librispeech_train_clean_100")
    speech_en_val = _gather("librispeech_dev_clean")
    if not speech_en_train and speech_en_val:
        speech_en_train = list(speech_en_val)

    noise_all = (
        _gather("musan", "musan/noise", substr="noise")
        + _gather("musan", "musan/speech", substr="speech")
        + _gather("slr28_rirs_noises", "RIRS_NOISES/pointsource_noises")
    )
    music_all = _gather("musan", "musan/music", substr="music")
    farend_extra = sorted(
        set(
            _gather("aec_challenge_synthetic_farend", substr="farend")
            + _gather("aec_challenge_synthetic_farend", substr="lpb")
        )
    )

    def _split_by_group(paths: List[str]) -> Tuple[List[str], List[str]]:
        if not paths:
            return [], []
        groups: Dict[str, List[str]] = {}
        for p in paths:
            groups.setdefault(_speaker_key(p), []).append(p)
        keys = sorted(groups.keys())
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_ratio))) if len(keys) > 1 else 0
        val_keys = set(keys[:n_val])
        tr, va = [], []
        for k, items in groups.items():
            (va if k in val_keys else tr).extend(items)
        return sorted(tr), sorted(va)

    zh_tr, zh_va = _split_by_group(speech_zh_all)
    if speech_en_train == speech_en_val and speech_en_train:
        en_tr, en_va = _split_by_group(speech_en_train)
    else:
        en_tr, en_va = sorted(speech_en_train), sorted(speech_en_val)
    ns_tr, ns_va = _split_by_group(noise_all)
    mu_tr, mu_va = _split_by_group(music_all)
    fe_tr, fe_va = _split_by_group(farend_extra)

    train_manifest = {
        "speech_zh": zh_tr,
        "speech_en": en_tr,
        "noise": ns_tr,
        "music": mu_tr,
        "farend_extra": fe_tr,
    }
    val_manifest = {
        "speech_zh": zh_va,
        "speech_en": en_va,
        "noise": ns_va if ns_va else ns_tr[: max(1, min(32, len(ns_tr)))],
        "music": mu_va if mu_va else mu_tr[: max(1, min(32, len(mu_tr)))],
        "farend_extra": fe_va if fe_va else fe_tr[: max(1, min(32, len(fe_tr)))],
    }

    tr_path = raw_root / "manifest_train.json"
    va_path = raw_root / "manifest_val.json"
    tr_path.write_text(json.dumps(train_manifest, indent=2), encoding="utf-8")
    va_path.write_text(json.dumps(val_manifest, indent=2), encoding="utf-8")
    print(
        f"[manifests] train: zh={len(zh_tr)} en={len(en_tr)} noise={len(ns_tr)} music={len(mu_tr)} | "
        f"val: zh={len(zh_va)} en={len(en_va)} noise={len(val_manifest['noise'])} music={len(val_manifest['music'])}"
    )
    return tr_path, va_path


def download_corpora(
    drive_root: Path,
    preset: str = "standard",
    keep_archives: bool = False,
    pack_corpora: bool = True,
    scratch_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Download, extract on scratch disk, and pack into compact 16 kHz FLAC ``.pack.zip`` on Drive."""
    raw_root = Path(drive_root) / "raw_corpora"
    packs_dir = raw_root / "packs"
    raw_root.mkdir(parents=True, exist_ok=True)
    packs_dir.mkdir(parents=True, exist_ok=True)

    if scratch_dir is None:
        colab_content = Path("/content")
        scratch_root = (colab_content / "raw_extract_scratch") if colab_content.is_dir() else (raw_root / "_scratch")
    else:
        scratch_root = Path(scratch_dir)
    archives_dir = scratch_root / "_archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    selected = [c for c in CORPORA if preset in c.presets]
    for spec in selected:
        pack_zip = packs_dir / f"{spec.name}.pack.zip"
        pack_ok = pack_zip.with_suffix(pack_zip.suffix + ".ok")
        if pack_corpora and pack_ok.exists() and pack_zip.exists():
            print(f"[ready packed] {pack_zip.name} ({pack_zip.stat().st_size / 1e6:.1f} MB)")
            continue
        extract_dir = (scratch_root / spec.name) if pack_corpora else (raw_root / spec.name)
        if not pack_corpora and (extract_dir / ".extracted.ok").exists():
            print(f"[ready] {spec.name}")
            continue

        arch_path = archives_dir / spec.archive_name
        try:
            _download_with_resume(spec.urls, arch_path)
            _extract_archive(arch_path, extract_dir)
            if pack_corpora:
                pack_directory_to_flac_zip(extract_dir, pack_zip, sample_rate=16000, sub_dirs=spec.pack_subdirs)
                shutil.rmtree(extract_dir, ignore_errors=True)
            if not keep_archives and arch_path.exists():
                arch_path.unlink()
        except Exception as exc:
            if spec.optional:
                print(f"[optional corpus skipped] {spec.name}: {exc}")
            else:
                raise

    return build_manifests(raw_root)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download & FLAC-pack public bilingual corpora to Google Drive.")
    ap.add_argument("--drive-root", type=Path, required=True)
    ap.add_argument("--preset", choices=("smoke", "standard", "large"), default="standard")
    ap.add_argument("--scratch-dir", type=Path, default=None, help="Fast local scratch dir for extraction")
    ap.add_argument("--no-pack-corpora", action="store_true", help="Keep loose WAV/FLAC files instead of .pack.zip")
    ap.add_argument("--keep-archives", action="store_true", help="Keep raw .tar.gz/.zip archives after extraction")
    args = ap.parse_args()
    download_corpora(
        drive_root=args.drive_root,
        preset=args.preset,
        keep_archives=args.keep_archives,
        pack_corpora=not args.no_pack_corpora,
        scratch_dir=args.scratch_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
