"""32-ERB fixed-point analysis pooling and synthesis interpolation tables for 512-pt STFT."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

ERB_A_HZ = 24.7
ERB_B_PER_HZ = 4.37e-3
Q15_ONE = 32767
Q15_UNIT = 32768


def hz_to_erb(f_hz: float) -> float:
    return 21.4 * math.log10(ERB_B_PER_HZ * max(f_hz, 0.0) + 1.0)


def erb_to_hz(erb: float) -> float:
    return (10.0 ** (erb / 21.4) - 1.0) / ERB_B_PER_HZ


@dataclass(frozen=True)
class ErbBandLayout:
    """Fixed-point Q15 32-ERB pooling & sparse 2-band synthesis interpolation tables."""

    sample_rate: int
    fft_size: int
    num_bands: int
    num_lf_bins: int
    center_bins: np.ndarray        # (B,) int32, strictly increasing in [2, 254]
    pool_lo: np.ndarray            # (B,) int32, inclusive bin start
    pool_hi: np.ndarray            # (B,) int32, exclusive bin end
    pool_w_q15: np.ndarray         # (B, 256) int16, each row sums to 32767
    pool_w_q15_i64_t: np.ndarray   # (256, B) int64 C-contiguous transpose for fast integer matmul
    pool_w_f32: np.ndarray         # (B, 256) float32
    interp_idx0: np.ndarray        # (257,) int32, lower band index in [0, B-2]
    interp_w0_q15: np.ndarray      # (257,) int16, weight on idx0; weight on idx0+1 is (32767 - w0) for k in 2..255
    interp_active: np.ndarray      # (257,) bool, True for k in 2..255 (clears <35 Hz & Nyquist)
    interp_mat_f32: np.ndarray     # (257, B) float32, exact match to sparse Q15 interpolation
    interp_mat_q15: np.ndarray     # (257, B) int16

    def pool_power_q18(self, power_q18: np.ndarray) -> np.ndarray:
        """Pool uint32/int64 Q18 bin powers (..., 256) -> (..., B) uint32 Q18 using Q15 weights."""
        p = np.asarray(power_q18, dtype=np.int64)[..., : self.fft_size // 2]
        pooled = (p @ self.pool_w_q15_i64_t + (1 << 14)) >> 15
        return np.clip(pooled, 0, 0x7FFFFFFF).astype(np.uint32)

    def pool_q15(self, vals_q15: np.ndarray) -> np.ndarray:
        """Pool Q15 per-bin values (..., 256) -> (..., B) int16 Q15."""
        v = np.asarray(vals_q15, dtype=np.int64)[..., : self.fft_size // 2]
        pooled = (v @ self.pool_w_q15_i64_t + (1 << 14)) >> 15
        return np.clip(pooled, -32768, 32767).astype(np.int16)

    def interpolate_gain_q15(self, band_gain_q15: np.ndarray) -> np.ndarray:
        """Sparse O(256) integer Q15 interpolation (..., B) -> (..., 257) int16 Q15."""
        g = np.asarray(band_gain_q15, dtype=np.int32)
        idx0 = self.interp_idx0
        w0 = self.interp_w0_q15.astype(np.int32)
        w1 = np.where(self.interp_active, Q15_ONE - w0, 0).astype(np.int32)
        g0 = g[..., idx0]
        g1 = g[..., np.minimum(idx0 + 1, self.num_bands - 1)]
        out = (g0 * w0 + g1 * w1 + (1 << 14)) >> 15
        out = np.where(self.interp_active, out, 0)
        return np.clip(out, 0, Q15_ONE).astype(np.int16)


def build_erb_layout(
    sample_rate: int = 16000,
    fft_size: int = 512,
    num_bands: int = 32,
    num_lf_bins: int = 48,
    f_min_hz: float = 62.5,
    f_max_hz: float = 7800.0,
) -> ErbBandLayout:
    """Build deterministic 32-ERB analysis/synthesis tables with exact unity partition on bins 2..255."""
    n_bins = fft_size // 2
    num_freqs = n_bins + 1
    df = float(sample_rate) / float(fft_size)

    erb_lo = hz_to_erb(f_min_hz)
    erb_hi = hz_to_erb(f_max_hz)
    erb_pts = np.linspace(erb_lo, erb_hi, num_bands, dtype=np.float64)
    raw_bins = [int(round(erb_to_hz(float(e)) / df)) for e in erb_pts]

    # Enforce strictly increasing integer bin centers within [2, n_bins - 2]
    centers = []
    min_bin = 2
    max_bin = n_bins - 2
    for b, cb in enumerate(raw_bins):
        remaining = num_bands - 1 - b
        lo_allowed = min_bin if b == 0 else centers[-1] + 1
        hi_allowed = max_bin - remaining
        centers.append(max(lo_allowed, min(hi_allowed, cb)))
    center_bins = np.asarray(centers, dtype=np.int32)

    # Triangular analysis pooling weights per band (normalized to sum to 32768 in Q15)
    pool_w_q15 = np.zeros((num_bands, n_bins), dtype=np.int16)
    pool_lo = np.zeros(num_bands, dtype=np.int32)
    pool_hi = np.zeros(num_bands, dtype=np.int32)
    for b in range(num_bands):
        c = int(center_bins[b])
        left = 2 if b == 0 else int(center_bins[b - 1])
        right = (n_bins - 1) if b == num_bands - 1 else int(center_bins[b + 1])

        w_f = np.zeros(n_bins, dtype=np.float64)
        if b == 0:
            w_f[2 : c + 1] = 1.0
        else:
            span_l = max(1, c - left)
            for k in range(left, c + 1):
                w_f[k] = float(k - left) / float(span_l)
        if b == num_bands - 1:
            w_f[c:n_bins] = 1.0
        else:
            span_r = max(1, right - c)
            for k in range(c, right + 1):
                w_f[k] = max(w_f[k], float(right - k) / float(span_r))

        if np.sum(w_f) <= 0.0:
            w_f[c] = 1.0
        w_f /= float(np.sum(w_f))

        # Quantize row to exact sum == Q15_ONE (32767) so single-bin bands never overflow int16
        w_q = np.floor(w_f * Q15_ONE).astype(np.int32)
        rem = int(Q15_ONE - int(np.sum(w_q)))
        if rem > 0:
            frac = w_f * Q15_ONE - w_q
            top_idx = np.argsort(-frac)[:rem]
            w_q[top_idx] += 1
        nz = np.nonzero(w_q > 0)[0]
        pool_lo[b] = int(nz[0])
        pool_hi[b] = int(nz[-1]) + 1
        pool_w_q15[b] = w_q.astype(np.int16)

    # Sparse 2-band piecewise-linear synthesis interpolation (exact unity on k in 2..255, 0 on k in {0,1,256})
    interp_idx0 = np.zeros(num_freqs, dtype=np.int32)
    interp_w0_q15 = np.zeros(num_freqs, dtype=np.int16)
    interp_active = np.zeros(num_freqs, dtype=bool)
    interp_mat_q15 = np.zeros((num_freqs, num_bands), dtype=np.int16)

    for k in range(2, n_bins):
        interp_active[k] = True
        if k <= int(center_bins[0]):
            idx0 = 0
            w0 = Q15_ONE
        elif k >= int(center_bins[-1]):
            idx0 = num_bands - 2
            w0 = 0
        else:
            b = int(np.searchsorted(center_bins, k, side="right")) - 1
            b = max(0, min(num_bands - 2, b))
            c0 = int(center_bins[b])
            c1 = int(center_bins[b + 1])
            frac = float(c1 - k) / float(max(1, c1 - c0))
            idx0 = b
            w0 = int(round(frac * Q15_ONE))
            w0 = max(0, min(Q15_ONE, w0))
        interp_idx0[k] = idx0
        interp_w0_q15[k] = np.int16(w0)
        interp_mat_q15[k, idx0] = np.int16(w0)
        interp_mat_q15[k, idx0 + 1] = np.int16(Q15_ONE - w0)

    pool_w_q15_i64_t = np.ascontiguousarray(pool_w_q15.astype(np.int64).T)
    pool_w_f32 = (pool_w_q15.astype(np.float32) / float(Q15_UNIT)).astype(np.float32)
    interp_mat_f32 = (interp_mat_q15.astype(np.float32) / float(Q15_ONE)).astype(np.float32)

    return ErbBandLayout(
        sample_rate=sample_rate,
        fft_size=fft_size,
        num_bands=num_bands,
        num_lf_bins=num_lf_bins,
        center_bins=center_bins,
        pool_lo=pool_lo,
        pool_hi=pool_hi,
        pool_w_q15=pool_w_q15,
        pool_w_q15_i64_t=pool_w_q15_i64_t,
        pool_w_f32=pool_w_f32,
        interp_idx0=interp_idx0,
        interp_w0_q15=interp_w0_q15,
        interp_active=interp_active,
        interp_mat_f32=interp_mat_f32,
        interp_mat_q15=interp_mat_q15,
    )
