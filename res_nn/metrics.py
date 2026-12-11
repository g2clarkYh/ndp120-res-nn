"""Telephony intelligibility & AEC evaluation metrics (STOI, SI-SDR, ERLE, DT Retention)."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

try:
    from pystoi import stoi as _pystoi
except Exception:
    _pystoi = None


def compute_stoi(clean: np.ndarray, enhanced: np.ndarray, fs: int = 16000) -> float:
    """Compute Short-Time Objective Intelligibility (STOI in [0, 1])."""
    c = np.asarray(clean, dtype=np.float64).reshape(-1)
    e = np.asarray(enhanced, dtype=np.float64).reshape(-1)
    n = min(c.size, e.size)
    if n < fs // 4:
        return 0.0
    c, e = c[:n], e[:n]
    if float(np.sqrt(np.mean(c * c))) < 1.0e-6:
        return 0.0
    if _pystoi is not None:
        val = float(_pystoi(c, e, fs, extended=False))
        return 0.0 if math.isnan(val) else val
    # Fallback correlation proxy if pystoi unavailable
    num = float(np.dot(c, e))
    den = float(np.linalg.norm(c) * np.linalg.norm(e) + 1.0e-12)
    return float(max(0.0, min(1.0, 0.5 + 0.5 * (num / den))))


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray, eps: float = 1.0e-12) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (dB)."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    n = min(ref.size, est.size)
    ref = ref[:n] - np.mean(ref[:n])
    est = est[:n] - np.mean(est[:n])
    ref_e = float(np.dot(ref, ref))
    if ref_e < eps:
        return 0.0
    proj = (float(np.dot(est, ref)) / ref_e) * ref
    noise = est - proj
    return float(10.0 * math.log10((float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps)))


def erle_db(mic: np.ndarray, out: np.ndarray, eps: float = 1.0e-12) -> float:
    """Echo Return Loss Enhancement (dB) on far-end single-talk or clean-gap segments."""
    m = np.asarray(mic, dtype=np.float64).reshape(-1)
    y = np.asarray(out, dtype=np.float64).reshape(-1)
    n = min(m.size, y.size)
    p_m = float(np.mean(m[:n] ** 2)) + eps
    p_y = float(np.mean(y[:n] ** 2)) + eps
    return float(10.0 * math.log10(p_m / p_y))


def waveform_corr(a: np.ndarray, b: np.ndarray, eps: float = 1.0e-12) -> float:
    """Zero-mean Pearson correlation between two waveforms."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x = x[:n] - np.mean(x[:n])
    y = y[:n] - np.mean(y[:n])
    return float(np.dot(x, y) / (math.sqrt(float(np.dot(x, x) * np.dot(y, y))) + eps))


def evaluate_pair(
    mic0: np.ndarray,
    enhanced: np.ndarray,
    clean_ref: np.ndarray | None = None,
    fs: int = 16000,
) -> Dict[str, float]:
    """Compute a summary dictionary of intelligibility and suppression metrics."""
    res: Dict[str, float] = {
        "erle_db": erle_db(mic0, enhanced),
        "out_rms_db": float(10.0 * math.log10(float(np.mean(np.asarray(enhanced, dtype=np.float64) ** 2)) + 1.0e-12)),
    }
    if clean_ref is not None and float(np.sqrt(np.mean(np.asarray(clean_ref, dtype=np.float64) ** 2))) > 1.0e-5:
        res["stoi"] = compute_stoi(clean_ref, enhanced, fs=fs)
        res["si_sdr_db"] = si_sdr_db(clean_ref, enhanced)
        res["near_corr"] = waveform_corr(clean_ref, enhanced)
    return res
