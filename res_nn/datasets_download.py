"""Resumable public bilingual corpus downloader targeting Google Drive persistent cache.

Downloads open-access 16 kHz Mandarin & English speech, noise/music, and real far-end echo clips
from public OpenSLR mirrors and Microsoft AEC-Challenge releases with HTTP Range resume and
speaker-disjoint train/val manifest generation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import tarfile
import urllib.error
import urllib.request
import zipfile
from typing import Dict, List, Sequence, Tuple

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

    # AISHELL-1 stores nested per-speaker wav/*.tar.gz inside data_aishell/wav/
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


def _collect_audio_files(root: Path, exts: Tuple[str, ...] = (".wav", ".flac")) -> List[str]:
    if not root.exists():
        return []
    found = [str(p) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    found.sort()
    return found


def _speaker_key(path_str: str) -> str:
    p = Path(path_str)
    return p.parent.name + "_" + hashlib.md5(str(p.parent).encode("utf-8")).hexdigest()[:6]


def build_manifests(raw_root: Path, val_ratio: float = 0.05, seed: int = 20261211) -> Tuple[Path, Path]:
    """Index extracted corpora into speaker-disjoint train and val JSON manifests."""
    rng = random.Random(seed)

    speech_zh_all: List[str] = []
    speech_en_train: List[str] = []
    speech_en_val: List[str] = []
    noise_all: List[str] = []
    music_all: List[str] = []
    farend_extra: List[str] = []

    # English clean speech
    speech_en_train.extend(_collect_audio_files(raw_root / "librispeech_train_clean_100"))
    speech_en_val.extend(_collect_audio_files(raw_root / "librispeech_dev_clean"))
    if not speech_en_train and speech_en_val:
        # Smoke preset fallback: split dev-clean by speaker
        speech_en_train = list(speech_en_val)

    # Mandarin clean speech (THCHS-30 + AISHELL-1)
    thchs_dir = raw_root / "thchs30" / "data_thchs30" / "data"
    if thchs_dir.is_dir():
        speech_zh_all.extend([str(p) for p in sorted(thchs_dir.glob("*.wav"))])
    else:
        speech_zh_all.extend(_collect_audio_files(raw_root / "thchs30"))
    aishell_dir = raw_root / "aishell1" / "data_aishell" / "wav"
    if aishell_dir.is_dir():
        speech_zh_all.extend(_collect_audio_files(aishell_dir))

    # MUSAN noise / music / babble
    musan_root = raw_root / "musan" / "musan"
    if musan_root.is_dir():
        noise_all.extend(_collect_audio_files(musan_root / "noise"))
        noise_all.extend(_collect_audio_files(musan_root / "speech"))
        music_all.extend(_collect_audio_files(musan_root / "music"))

    # SLR28 isotropic & point-source noises
    slr28_noise = raw_root / "slr28_rirs_noises" / "RIRS_NOISES" / "pointsource_noises"
    if slr28_noise.is_dir():
        noise_all.extend(_collect_audio_files(slr28_noise))

    # Optional AEC-Challenge farend clips
    aec_root = raw_root / "aec_challenge_synthetic_farend"
    if aec_root.is_dir():
        for p in _collect_audio_files(aec_root):
            if "farend" in p.lower() or "lpb" in p.lower():
                farend_extra.append(p)

    # Speaker-disjoint split for Mandarin & noises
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
    if speech_en_train is speech_en_val or (speech_en_train == speech_en_val and speech_en_train):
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


def download_corpora(drive_root: Path, preset: str = "standard", keep_archives: bool = True) -> Tuple[Path, Path]:
    """Download and extract all corpora in ``preset`` directly onto ``drive_root/raw_corpora``."""
    raw_root = Path(drive_root) / "raw_corpora"
    archives_dir = raw_root / "_archives"
    raw_root.mkdir(parents=True, exist_ok=True)
    archives_dir.mkdir(parents=True, exist_ok=True)

    selected = [c for c in CORPORA if preset in c.presets]
    for spec in selected:
        out_dir = raw_root / spec.name
        if (out_dir / ".extracted.ok").exists():
            print(f"[ready] {spec.name}")
            continue
        arch_path = archives_dir / spec.archive_name
        try:
            _download_with_resume(spec.urls, arch_path)
            _extract_archive(arch_path, out_dir)
            if not keep_archives and arch_path.exists():
                arch_path.unlink()
        except Exception as exc:
            if spec.optional:
                print(f"[optional corpus skipped] {spec.name}: {exc}")
            else:
                raise
    return build_manifests(raw_root)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download public bilingual corpora to Google Drive.")
    ap.add_argument("--drive-root", type=Path, required=True, help="Persistent root directory (e.g. /content/drive/MyDrive/ndp120_res_nn)")
    ap.add_argument("--preset", choices=("smoke", "standard", "large"), default="standard")
    ap.add_argument("--delete-archives", action="store_true", help="Delete .tar.gz/.zip archives after extraction")
    args = ap.parse_args()
    download_corpora(args.drive_root, preset=args.preset, keep_archives=not args.delete_archives)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
