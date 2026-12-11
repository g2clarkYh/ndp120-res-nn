"""16 kHz mono/stereo WAV & FLAC I/O helpers with O(1) ``pack.zip::member`` archive reader."""
from __future__ import annotations

import io
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

try:
    import soundfile as _sf
except Exception:
    _sf = None

# Per-process ZipFile cache keyed by (pid, zip_path) so multiprocessing workers never share file descriptors
_ZIP_CACHE: Dict[Tuple[int, str], zipfile.ZipFile] = {}
_ZIP_CACHE_MAX = 16


def _get_cached_zip(zip_path: str) -> zipfile.ZipFile:
    key = (os.getpid(), zip_path)
    zf = _ZIP_CACHE.get(key)
    if zf is not None and zf.fp is not None:
        return zf
    if len(_ZIP_CACHE) >= _ZIP_CACHE_MAX:
        old_key = next(iter(_ZIP_CACHE))
        old_zf = _ZIP_CACHE.pop(old_key)
        try:
            old_zf.close()
        except Exception:
            pass
    zf = zipfile.ZipFile(zip_path, "r")
    _ZIP_CACHE[key] = zf
    return zf


def close_zip_cache() -> None:
    """Close all cached ``ZipFile`` handles in the current process."""
    for zf in list(_ZIP_CACHE.values()):
        try:
            zf.close()
        except Exception:
            pass
    _ZIP_CACHE.clear()


def _decode_audio_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    bio = io.BytesIO(raw_bytes)
    if _sf is not None:
        data, sr = _sf.read(bio, dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)
    sr, raw = wavfile.read(bio)
    if raw.dtype == np.int16:
        arr = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        arr = raw.astype(np.float32) / 2147483648.0
    elif raw.dtype == np.uint8:
        arr = (raw.astype(np.float32) - 128.0) / 128.0
    else:
        arr = raw.astype(np.float32)
    return arr, int(sr)


def split_virtual_path(path: Path | str) -> Tuple[str, Optional[str]]:
    """Split ``archive.pack.zip::member.flac`` into ``(zip_path, member)``, or ``(path, None)``."""
    s = str(path)
    if "::" in s:
        zip_path, member = s.split("::", 1)
        return zip_path, member
    return s, None


def read_audio(path: Path | str, target_sr: int = 16000, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Read WAV/FLAC audio (or ``archive.pack.zip::member.flac``) as float32 in [-1, 1]."""
    path_str, member = split_virtual_path(path)
    if member is not None:
        zf = _get_cached_zip(path_str)
        arr, sr = _decode_audio_bytes(zf.read(member))
    else:
        p = Path(path_str)
        if _sf is not None:
            data, sr = _sf.read(str(p), dtype="float32", always_2d=False)
            arr = np.asarray(data, dtype=np.float32)
            sr = int(sr)
        else:
            sr, raw = wavfile.read(str(p))
            if raw.dtype == np.int16:
                arr = raw.astype(np.float32) / 32768.0
            elif raw.dtype == np.int32:
                arr = raw.astype(np.float32) / 2147483648.0
            elif raw.dtype == np.uint8:
                arr = (raw.astype(np.float32) - 128.0) / 128.0
            else:
                arr = raw.astype(np.float32)
            sr = int(sr)

    if mono and arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    if target_sr > 0 and sr != target_sr and arr.size > 0:
        g = math.gcd(sr, target_sr)
        up = target_sr // g
        down = sr // g
        if arr.ndim == 1:
            arr = resample_poly(arr, up, down).astype(np.float32)
        else:
            arr = resample_poly(arr, up, down, axis=0).astype(np.float32)
        sr = target_sr
    return arr.astype(np.float32, copy=False), sr


def encode_audio_to_flac_bytes(audio: np.ndarray, sample_rate: int = 16000) -> Tuple[str, bytes]:
    """Encode 16 kHz mono audio into lossless 16-bit FLAC bytes (or PCM16 WAV fallback)."""
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 0.99996948)
    bio = io.BytesIO()
    if _sf is not None:
        try:
            _sf.write(bio, arr, int(sample_rate), format="FLAC", subtype="PCM_16")
            return ".flac", bio.getvalue()
        except Exception:
            bio = io.BytesIO()
    pcm = np.clip(np.round(arr * 32768.0), -32768.0, 32767.0).astype(np.int16)
    wavfile.write(bio, int(sample_rate), pcm)
    return ".wav", bio.getvalue()


def write_wav_pcm16(path: Path | str, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write float [-1, 1] mono or multi-channel audio as 16-bit PCM WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float64)
    pcm = np.clip(np.round(arr * 32768.0), -32768.0, 32767.0).astype(np.int16)
    wavfile.write(str(p), int(sample_rate), pcm)
    return p


def fit_length(x: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly crop or loop-pad a 1D audio signal to ``target_len`` samples."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if arr.size == target_len:
        return arr.copy()
    if arr.size > target_len:
        start = int(rng.integers(0, arr.size - target_len + 1))
        return arr[start : start + target_len].copy()
    reps = (target_len + arr.size - 1) // arr.size
    tiled = np.tile(arr, reps)
    return tiled[:target_len].copy()


def rms_db(x: np.ndarray, eps: float = 1.0e-12) -> float:
    """Compute RMS level in dBFS."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    return float(10.0 * math.log10(float(np.mean(arr * arr)) + eps))
