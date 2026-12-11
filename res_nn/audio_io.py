"""16 kHz mono/stereo WAV & FLAC I/O helpers with zero mandatory external codec dependencies."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

try:
    import soundfile as _sf
except Exception:
    _sf = None


def read_audio(path: Path | str, target_sr: int = 16000, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Read WAV/FLAC audio as float32 in [-1.0, 1.0] and resample to ``target_sr``."""
    p = Path(path)
    if _sf is not None:
        data, sr = _sf.read(str(p), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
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

    if mono and arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    sr = int(sr)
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
