"""Self-contained Linear AEC + PBFD-512 TDC + DS Front-End & Decoupled UniversalResNNFeatureExtractor.

Strictly standalone (zero imports outside ``res_nn``). ``UniversalResNNFeatureExtractor`` depends
ONLY on the STFT grid (16 kHz / 512 FFT / 256 hop) and works with any linear front-end (1-mic or
multi-mic, Kalman / NLMS / PBFDAF / RLS / external AEC / no-AEC pure NS) and any mic spacing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.signal import lfilter

from .band_layout import ErbBandLayout, build_erb_layout
from .config import AudioDSPConfig

REAL_DTYPE = np.float32
COMPLEX_DTYPE = np.complex64
EPS = float(np.finfo(REAL_DTYPE).eps)
REALMIN = float(np.finfo(REAL_DTYPE).tiny)

BUTTERWORTH_Q = float(1.0 / math.sqrt(2.0))
NOISE_REL_FLOOR = 1.0e-9
NULL_DOF_FACTOR = 2.0
SABINE_DECAY_EXP = -6.0
ERB_A_HZ = 24.7
ERB_B_PER_HZ = 4.37e-3

# Verified PBFD-512 online TDC constants
TDC_ENERGY_FAR_THRESH = 1.584893e-7
TDC_ENERGY_MIC_THRESH = 1.584893e-7
TDC_DIVERGE_FAR_THRESH = TDC_ENERGY_FAR_THRESH
TDC_BIN_MIN = 4
TDC_BIN_MAX = 224
TDC_NEG_MAX_SAMPLES = 160
TDC_PEAK_ABS_THRESH = 0.035
TDC_PAR_THRESH = 3.5
TDC_NOISE_SIGMA_FACTOR = 3.5
TDC_DIRECT_PATH_RATIO = 0.50
TDC_CONSEC_AGREE_REQUIRED = 3
TDC_CONSEC_AGREE_TOLERANCE = 3
TDC_HI_BIN_MIN = 129
TDC_HI_BIN_MAX = TDC_BIN_MAX
TDC_CAND_MAX = 6
TDC_CAND_MIN_SEP = 24
TDC_PEAK_DOMINANCE_FULL = 2.0
TDC_PEAK_DOMINANCE_EDGE = 1.5
TDC_HI_SCORE_MIN = 4.8
TDC_HI_FULLBAND_SUPPORT = 0.8
TDC_DIVERGE_FRAME_THRESH = 60
TDC_DIVERGE_ERLE_THRESH_DB = 4.0
TDC_DIVERGE_COH_EX_MIN = 0.30
TDC_DIVERGE_SEVERE_RATIO = 3
TDC_JUMP_SAMPLE_THRESH = 24
TDC_INIT_ERLE_DB = 10.0
TDC_EPSILON = 1.0e-7
TDC_DENOM_FLOOR = 1.0e-6

# Fixed-point feature quantization constants
Q18_SCALE = float(1 << 18)
Q18_MAX = 0x7FFFFFFF
LOG2_Q8_FLOOR = -18 * 256  # floor when Q18 power == 0 (2^-18)
FEAT_Q8_MIN = -4096        # -16.0 in Q8
FEAT_Q8_MAX = 4095         # +15.996 in Q8


def _cpow(z: np.ndarray) -> np.ndarray:
    return (z.real * z.real + z.imag * z.imag).astype(REAL_DTYPE)


def _ema_1d_c(x: np.ndarray, alpha: float) -> np.ndarray:
    """Exact compiled-C causal EMA along axis=0: y[0]=x[0], y[t]=a*y[t-1]+(1-a)*x[t]."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] <= 1:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    b = np.array([1.0 - float(alpha)], dtype=np.float64)
    a = np.array([1.0, -float(alpha)], dtype=np.float64)
    zi = arr[0:1] * float(alpha)
    out[1:], _ = lfilter(b, a, arr[1:], axis=0, zi=zi)
    return out


def _batch_stft_rfft(signal: np.ndarray, window: np.ndarray, hop: int, nfft: int) -> np.ndarray:
    """Exact batched 50%-overlap causal STFT matching StreamingSTFT.analyze frame-by-frame."""
    arr = np.asarray(signal, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    n_frames = n_samples // hop
    if n_frames <= 0:
        out = np.zeros((0, nfft // 2 + 1, n_ch), dtype=np.complex128)
        return out[:, :, 0] if was_1d else out
    # Prepend hop zeros so frame 0 sees [zeros(hop), arr[0:hop]], matching StreamingSTFT._in_buf init
    padded = np.zeros((n_frames * hop + (nfft - hop), n_ch), dtype=np.float64)
    padded[nfft - hop : nfft - hop + n_frames * hop] = arr[: n_frames * hop]
    s0, s1 = padded.strides
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, nfft, n_ch),
        strides=(hop * s0, s0, s1),
    )
    spec = np.fft.rfft(frames * window[None, :, None], axis=1)
    return spec[:, :, 0] if was_1d else spec


def log2_u32_q8(val_u32: np.ndarray, q_frac_bits: int = 18) -> np.ndarray:
    """Exact Xtensa XT_NSAU-compatible integer log2 approximation in Q8 (1 LSB = 1/256 log2 unit).

    For ``v > 0``, let ``msb = floor(log2(v))`` (equivalent to ``31 - clz32(v)``).
    The fractional 8 bits are ``((v << (31 - msb)) >> 23) & 0xFF`` (linear mantissa in [0, 255]).
    Returns ``int32`` Q8 value representing ``log2(v / 2^q_frac_bits) * 256``.
    For ``v == 0``, returns ``-q_frac_bits * 256``.
    """
    arr = np.asarray(val_u32, dtype=np.uint32)
    out = np.full(arr.shape, -int(q_frac_bits) * 256, dtype=np.int32)
    nz = arr > 0
    if not np.any(nz):
        return out
    v = arr[nz].astype(np.uint64)
    # Compute msb = floor(log2(v)) exactly for uint32 via frexp on float64 (exact for all 32-bit ints)
    _, exp = np.frexp(v.astype(np.float64))
    msb = (exp - 1).astype(np.int32)
    shift = (31 - msb).astype(np.uint64)
    norm = (v << shift) & np.uint64(0xFFFFFFFF)
    mant8 = ((norm >> np.uint64(23)) & np.uint64(0xFF)).astype(np.int32)
    out[nz] = (msb - int(q_frac_bits)) * 256 + mant8
    return out


def highpass_coeffs(fc: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """RBJ 2nd-order Butterworth high-pass filter coefficients."""
    w0 = 2.0 * math.pi * float(fc) / float(fs)
    alpha = math.sin(w0) * BUTTERWORTH_Q
    cw = math.cos(w0)
    b = np.array([(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0], dtype=np.float64)
    a = np.array([1.0 + alpha, -2.0 * cw, 1.0 - alpha], dtype=np.float64)
    return b / a[0], a / a[0]


class CausalHPF:
    """Multi-channel causal RBJ 2nd-order Butterworth high-pass filter."""

    def __init__(self, fc_hz: float = 80.0, fs: float = 16000.0, num_channels: int = 1) -> None:
        self.fc_hz = float(fc_hz)
        self.fs = float(fs)
        self.num_channels = int(num_channels)
        self.coeffs: Optional[Tuple[np.ndarray, np.ndarray]] = (
            highpass_coeffs(self.fc_hz, self.fs) if self.fc_hz > 0.0 else None
        )
        self._zi = np.zeros((2, self.num_channels), dtype=np.float64)

    def reset(self) -> None:
        self._zi.fill(0.0)

    def process(self, hop: np.ndarray, *, flush: bool = False) -> np.ndarray:
        arr = np.asarray(hop, dtype=np.float64)
        if flush or self.coeffs is None:
            return arr.copy()
        b, a = self.coeffs
        if arr.ndim == 1:
            y, z = lfilter(b, a, arr, zi=self._zi[:, 0])
            self._zi[:, 0] = z
            return y.astype(np.float64)
        out = np.empty_like(arr, dtype=np.float64)
        for c in range(self.num_channels):
            y, z = lfilter(b, a, arr[:, c], zi=self._zi[:, c])
            self._zi[:, c] = z
            out[:, c] = y
        return out


class StreamingSTFT:
    """Strictly causal 50%-overlap 512/256 periodic sqrt-Hann WOLA engine."""

    def __init__(self, sample_rate: int = 16000, fft_size: int = 512, hop_size: int = 256, num_mics: int = 2) -> None:
        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size)
        self.hop_size = int(hop_size)
        self.num_mics = int(num_mics)
        idx = np.arange(self.fft_size, dtype=np.float64)
        self.window = np.sqrt(0.5 * (1.0 - np.cos((2.0 * np.pi * idx) / float(self.fft_size))))
        self.num_freqs = self.fft_size // 2 + 1
        self._in_buf = np.zeros((self.fft_size, self.num_mics), dtype=np.float64)
        self._ola_buf = np.zeros(self.hop_size, dtype=np.float64)

    def reset(self) -> None:
        self._in_buf.fill(0.0)
        self._ola_buf.fill(0.0)

    def analyze(self, hop_frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(hop_frame, dtype=np.float64)
        if frame.ndim == 1 and self.num_mics == 1:
            frame = frame[:, None]
        self._in_buf[: self.hop_size] = self._in_buf[self.hop_size :]
        self._in_buf[self.hop_size :] = frame
        windowed = self._in_buf * self.window[:, None]
        return np.fft.rfft(windowed, axis=0).astype(np.complex128)

    def synthesize(self, Y_f: np.ndarray) -> np.ndarray:
        spec = np.asarray(Y_f, dtype=np.complex128)
        time_win = np.fft.irfft(spec, n=self.fft_size) * self.window
        out = self._ola_buf + time_win[: self.hop_size]
        self._ola_buf = time_win[self.hop_size :].copy()
        return out.astype(np.float64)


@dataclass
class _TdcBlockStat:
    sum_abs: float = 0.0
    sum_val: float = 0.0
    sum_sq: float = 0.0
    pk_val: float = -1.0e9
    pk_lag: int = 0
    n_reg: int = 0


class StreamingPbfdTdc:
    """Frame-amortized PBFD-512 online Time Delay Compensator matching NDP120 sk_afe_tdc.c."""

    def __init__(
        self,
        fs: int = 16000,
        nfft: int = 512,
        hop: int = 256,
        min_delay_samples: int = 1,
        max_delay_samples: int = 768,
    ) -> None:
        self.fs = int(fs)
        self.nfft = int(nfft)
        self.hop = int(hop)
        self.n_bins = self.nfft // 2
        self.K = max(1, (int(max_delay_samples) + self.hop) // self.hop)
        self.max_delay_spl = min(int(max_delay_samples), self.K * self.hop - 1)
        self.min_delay_spl = max(1, int(min_delay_samples))
        self.warmup_frames = self.K

        self.bin_min = min(TDC_BIN_MIN, self.n_bins - 1)
        self.bin_max = min(TDC_BIN_MAX, self.n_bins - 1)
        self.hi_bin_min = min(TDC_HI_BIN_MIN, self.bin_max)
        self.hi_bin_max = self.bin_max

        self._X_hist = np.zeros((self.K, self.n_bins), dtype=np.complex64)
        self._S_xy = np.zeros((self.K, self.n_bins), dtype=np.complex64)
        self._S_xx = np.zeros((self.K, self.n_bins), dtype=np.float32)
        self._S_yy = np.zeros(self.n_bins, dtype=np.float32)
        self._cc_full = np.zeros(self.K * self.hop, dtype=np.float32)
        self._blk_stats = [_TdcBlockStat() for _ in range(self.K)]
        self._neg_stat = _TdcBlockStat()

        self.dly_current: int = 0
        self.cand_lag: int = 0
        self.consec_agree: int = 0
        self.locked: bool = False
        self.total_frames: int = 0
        self.active_frames: int = 0
        self.diverge_cnt: int = 0
        self.last_erle_db: float = TDC_INIT_ERLE_DB
        self.last_coh_ex: float = 0.0
        self.prev_locked_delay: int = 0
        self.delay_jumped: bool = False
        self._x_head: int = 0
        self.reset()

    def reset(self) -> None:
        self._X_hist.fill(0.0)
        self._S_xy.fill(0.0)
        self._S_xx.fill(0.0)
        self._S_yy.fill(0.0)
        self._cc_full.fill(0.0)
        self._blk_stats = [_TdcBlockStat() for _ in range(self.K)]
        self._neg_stat = _TdcBlockStat()
        self.dly_current = 0
        self.cand_lag = 0
        self.consec_agree = 0
        self.locked = False
        self.total_frames = 0
        self.active_frames = 0
        self.diverge_cnt = 0
        self.last_erle_db = TDC_INIT_ERLE_DB
        self.last_coh_ex = 0.0
        self.prev_locked_delay = 0
        self.delay_jumped = False
        self._x_head = 0

    def feedback_erle(self, erle_db: float, coh_ex: float) -> None:
        self.last_erle_db = float(erle_db)
        self.last_coh_ex = float(coh_ex)

    def _unlock_search(self) -> None:
        self.locked = False
        self.consec_agree = 0
        self._S_xy.fill(0.0)
        self._S_xx.fill(0.0)
        self._S_yy.fill(0.0)
        self._cc_full.fill(0.0)
        self._blk_stats = [_TdcBlockStat() for _ in range(self.K)]
        self._neg_stat = _TdcBlockStat()
        self.total_frames = 0
        self.active_frames = 0
        self.diverge_cnt = 0

    def _compute_block_ifft(self, k_blk: int) -> None:
        b0, b1 = self.bin_min, self.bin_max + 1
        spec = np.zeros(self.n_bins + 1, dtype=np.complex64)
        denom = np.sqrt(self._S_xx[k_blk, b0:b1] * self._S_yy[b0:b1]) + np.float32(TDC_EPSILON)
        valid = denom > np.float32(TDC_DENOM_FLOOR)
        sxy = self._S_xy[k_blk, b0:b1]
        spec[b0:b1] = np.where(valid, sxy / np.where(valid, denom, np.float32(1.0)), np.complex64(0.0))
        spec[self.n_bins] = 0.0 + 0.0j
        cc_time = np.fft.irfft(spec, n=self.nfft).astype(np.float32)
        self._cc_full[k_blk * self.hop : (k_blk + 1) * self.hop] = cc_time[: self.hop]

        if k_blk == 0 and self.min_delay_spl <= 1:
            neg_max = min(TDC_NEG_MAX_SAMPLES, self.nfft - 1)
            idxs = np.array([0] + [self.nfft - d for d in range(1, neg_max + 1)], dtype=np.int64)
            vals = cc_time[idxs].astype(np.float64)
            pk_i = int(np.argmax(vals))
            self._neg_stat = _TdcBlockStat(
                sum_abs=float(np.sum(np.abs(vals))),
                sum_val=float(np.sum(vals)),
                sum_sq=float(np.sum(vals * vals)),
                pk_val=float(vals[pk_i]),
                pk_lag=-pk_i,
                n_reg=neg_max + 1,
            )

        total_cc_len = self.K * self.hop
        idx_start = min(self.min_delay_spl, total_cc_len - 1)
        idx_end = min(self.max_delay_spl, total_cc_len - 1)
        start_j = max(k_blk * self.hop, idx_start)
        end_j = min((k_blk + 1) * self.hop - 1, idx_end)
        if end_j >= start_j:
            seg = self._cc_full[start_j : end_j + 1].astype(np.float64)
            pk_i = int(np.argmax(seg))
            self._blk_stats[k_blk] = _TdcBlockStat(
                sum_abs=float(np.sum(np.abs(seg))),
                sum_val=float(np.sum(seg)),
                sum_sq=float(np.sum(seg * seg)),
                pk_val=float(seg[pk_i]),
                pk_lag=start_j + pk_i,
                n_reg=end_j - start_j + 1,
            )
        else:
            self._blk_stats[k_blk] = _TdcBlockStat(pk_lag=k_blk * self.hop, n_reg=0)

    def _hi_score(self, lag: int) -> float:
        if lag <= 0:
            k = 0
            loc = lag % self.nfft
        else:
            k = lag // self.hop
            loc = lag - k * self.hop
        if k < 0 or k >= self.K:
            return -1.0e9
        f_idx = np.arange(self.hi_bin_min, self.hi_bin_max + 1, dtype=np.float64)
        sxy = self._S_xy[k, self.hi_bin_min : self.hi_bin_max + 1]
        sxx = self._S_xx[k, self.hi_bin_min : self.hi_bin_max + 1].astype(np.float64)
        syy = self._S_yy[self.hi_bin_min : self.hi_bin_max + 1].astype(np.float64)
        den = np.sqrt(sxx * syy) + TDC_EPSILON
        valid = den > TDC_DENOM_FLOOR
        if not np.any(valid):
            return 0.0
        th = (2.0 * math.pi * float(loc) / float(self.nfft)) * f_idx[valid]
        sr = sxy.real[valid].astype(np.float64)
        si = sxy.imag[valid].astype(np.float64)
        return float(np.sum((sr * np.cos(th) - si * np.sin(th)) / den[valid]))

    def _collect_candidates(self, lo: int, hi: int, direct_lag: int) -> list:
        cc = self._cc_full
        peaks = []
        for lag in range(lo + 1, hi):
            v = float(cc[lag])
            if v >= float(cc[lag - 1]) and v >= float(cc[lag + 1]):
                peaks.append((v, lag))
        peaks.sort(key=lambda x: x[0], reverse=True)
        out = []
        if lo <= direct_lag <= hi:
            out.append(direct_lag)
        for _, lag in peaks:
            if len(out) >= TDC_CAND_MAX:
                break
            if all(abs(lag - prev) >= TDC_CAND_MIN_SEP for prev in out):
                out.append(lag)
        return out

    def _search_and_vote(self) -> None:
        if (self.active_frames % self.K != 0) or (self.active_frames < self.warmup_frames):
            return
        total_cc_len = self.K * self.hop
        idx_start = min(self.min_delay_spl, total_cc_len - 1)
        idx_end = min(self.max_delay_spl, total_cc_len - 1)
        if idx_end < idx_start:
            return

        sum_abs = sum_val = sum_sq = 0.0
        pk_val = -1.0e9
        global_lag = idx_start
        n_reg = 0
        for st in self._blk_stats:
            if st.n_reg > 0:
                sum_abs += st.sum_abs
                sum_val += st.sum_val
                sum_sq += st.sum_sq
                n_reg += st.n_reg
                if st.pk_val > pk_val:
                    pk_val = st.pk_val
                    global_lag = st.pk_lag
        if self._neg_stat.n_reg > 0:
            sum_abs += self._neg_stat.sum_abs
            sum_val += self._neg_stat.sum_val
            sum_sq += self._neg_stat.sum_sq
            n_reg += self._neg_stat.n_reg
            if self._neg_stat.pk_val > pk_val:
                pk_val = self._neg_stat.pk_val
                global_lag = self._neg_stat.pk_lag
        if n_reg <= 0:
            return

        mu_floor = sum_abs / float(n_reg)
        mean_v = sum_val / float(n_reg)
        var = max(0.0, (sum_sq - float(n_reg) * mean_v * mean_v) / float(n_reg - 1)) if n_reg > 1 else 0.0
        th_noise = mu_floor + TDC_NOISE_SIGMA_FACTOR * math.sqrt(var)
        par = pk_val / (mu_floor + 1.0e-9)
        if not (pk_val >= TDC_PEAK_ABS_THRESH and par >= TDC_PAR_THRESH and pk_val >= th_noise):
            return

        direct_lag = global_lag
        if global_lag > 0:
            direct_thresh = TDC_DIRECT_PATH_RATIO * pk_val
            for lag in range(self.min_delay_spl, global_lag):
                v = float(self._cc_full[lag])
                if v >= direct_thresh and v >= TDC_PEAK_ABS_THRESH and v >= th_noise:
                    if 1 <= lag < total_cc_len - 1 and v > float(self._cc_full[lag - 1]) and v > float(self._cc_full[lag + 1]):
                        direct_lag = lag
                        break

        chosen = direct_lag
        need = TDC_CONSEC_AGREE_REQUIRED
        cands = self._collect_candidates(idx_start, idx_end, direct_lag)
        pk2 = 0.0
        for c_lag in cands:
            if abs(c_lag - global_lag) >= TDC_CAND_MIN_SEP:
                pk2 = max(pk2, float(self._cc_full[c_lag]))
        if self._neg_stat.n_reg > 0 and abs(self._neg_stat.pk_lag - global_lag) >= TDC_CAND_MIN_SEP:
            pk2 = max(pk2, self._neg_stat.pk_val)
        dom = pk_val / (pk2 + 1.0e-9)

        hi_best = -1.0e9
        hi_lag = direct_lag
        if direct_lag <= 0 and self._neg_stat.n_reg > 0:
            hi_best = self._hi_score(direct_lag)
            hi_lag = direct_lag
        for c_lag in cands:
            hi = self._hi_score(c_lag)
            if hi > hi_best:
                hi_best = hi
                hi_lag = c_lag
        hi_cc = self._neg_stat.pk_val if hi_lag <= 0 else float(self._cc_full[hi_lag])

        if dom >= TDC_PEAK_DOMINANCE_FULL:
            chosen = global_lag
            need = 2
        elif dom >= TDC_PEAK_DOMINANCE_EDGE:
            chosen = global_lag
            need = TDC_CONSEC_AGREE_REQUIRED
        elif hi_best >= TDC_HI_SCORE_MIN and hi_cc >= TDC_HI_FULLBAND_SUPPORT * pk_val:
            chosen = hi_lag
            need = TDC_CONSEC_AGREE_REQUIRED
        if chosen < 0:
            chosen = 0

        if abs(chosen - self.cand_lag) <= TDC_CONSEC_AGREE_TOLERANCE:
            self.consec_agree += 1
        else:
            self.consec_agree = 1
            self.cand_lag = chosen

        if self.consec_agree >= need:
            new_dly = 0 if self.cand_lag <= 0 else max(self.cand_lag, self.min_delay_spl)
            if self.prev_locked_delay > 0 and abs(new_dly - self.prev_locked_delay) >= TDC_JUMP_SAMPLE_THRESH:
                self.delay_jumped = True
            self.dly_current = new_dly
            self.prev_locked_delay = new_dly
            self.locked = True
            self.diverge_cnt = 0

    def process_spectrum(
        self,
        X_far_spec: np.ndarray,
        X_mic0_spec: np.ndarray,
        far_hop: np.ndarray,
        mic0_hop: np.ndarray,
    ) -> int:
        self.delay_jumped = False
        self.total_frames += 1

        ef = float(np.mean(np.asarray(far_hop, dtype=np.float64) ** 2))
        if self.locked:
            step = 0
            if ef > TDC_DIVERGE_FAR_THRESH:
                if self.last_erle_db <= TDC_DIVERGE_ERLE_THRESH_DB and self.last_coh_ex >= TDC_DIVERGE_COH_EX_MIN:
                    step = TDC_DIVERGE_SEVERE_RATIO
                elif self.last_erle_db <= 0.0:
                    step = 1
            if step > 0:
                self.diverge_cnt += step
                if self.diverge_cnt > TDC_DIVERGE_FRAME_THRESH * TDC_DIVERGE_SEVERE_RATIO:
                    self._unlock_search()
                else:
                    return self.dly_current
            else:
                if self.diverge_cnt > 0:
                    self.diverge_cnt -= 1
                return self.dly_current

        if ef <= TDC_ENERGY_FAR_THRESH:
            return self.dly_current

        self._x_head = (self._x_head - 1) % self.K
        self._X_hist[self._x_head] = np.asarray(X_far_spec[: self.n_bins], dtype=np.complex64)

        em = float(np.mean(np.asarray(mic0_hop, dtype=np.float64) ** 2))
        if em > TDC_ENERGY_MIC_THRESH and self.total_frames > self.K + 1:
            self.active_frames += 1
            b0, b1 = self.bin_min, self.bin_max + 1
            M_b = np.asarray(X_mic0_spec[b0:b1], dtype=np.complex64)
            self._S_yy[b0:b1] += (M_b.real * M_b.real + M_b.imag * M_b.imag).astype(np.float32)
            for k in range(self.K):
                Xk = self._X_hist[(self._x_head + k) % self.K, b0:b1]
                self._S_xx[k, b0:b1] += (Xk.real * Xk.real + Xk.imag * Xk.imag).astype(np.float32)
                self._S_xy[k, b0:b1] += (M_b * np.conj(Xk)).astype(np.complex64)
            k_blk = (self.active_frames - 1) % self.K
            self._compute_block_ifft(k_blk)
            self._search_and_vote()
        return self.dly_current


class CausalReferenceAligner:
    """Shared far-end delay FIFO, STFT analyzer, and online/fixed TDC manager."""

    def __init__(
        self,
        fs: int = 16000,
        nfft: int = 512,
        hop: int = 256,
        tdc_mode: str = "online",
        ref_delay_samples: int = 0,
        max_ref_delay_samples: int = 768,
        causal_margin_samples: int = 16,
    ) -> None:
        self.fs = int(fs)
        self.nfft = int(nfft)
        self.hop = int(hop)
        self.tdc_mode = tdc_mode
        self.fixed_delay_samples = max(0, int(ref_delay_samples))
        self.max_ref_delay_samples = max(self.fixed_delay_samples, int(max_ref_delay_samples))
        self.causal_margin_samples = max(0, int(causal_margin_samples))

        min_cap = self.max_ref_delay_samples + 4 * self.hop
        self._fifo_cap = 1 << (min_cap - 1).bit_length()
        self._fifo_mask = self._fifo_cap - 1
        self._far_fifo = np.zeros(self._fifo_cap, dtype=np.float64)
        self._w_idx = 0

        self._far_stft = StreamingSTFT(self.fs, self.nfft, self.hop, num_mics=1)
        self._raw_far_stft = StreamingSTFT(self.fs, self.nfft, self.hop, num_mics=1)
        self.tdc: Optional[StreamingPbfdTdc] = (
            StreamingPbfdTdc(fs=self.fs, nfft=self.nfft, hop=self.hop, max_delay_samples=self.max_ref_delay_samples)
            if tdc_mode == "online"
            else None
        )
        self._ramp = np.arange(self.hop, dtype=np.float64) / float(self.hop)
        self.est_delay_samples = self.fixed_delay_samples
        self.applied_delay_samples = self.fixed_delay_samples
        self.reset()

    def reset(self) -> None:
        self._far_fifo.fill(0.0)
        self._w_idx = 0
        self._far_stft.reset()
        self._raw_far_stft.reset()
        if self.tdc is not None:
            self.tdc.reset()
            self.est_delay_samples = 0
            self.applied_delay_samples = 0
        else:
            self.est_delay_samples = self.fixed_delay_samples
            self.applied_delay_samples = self.fixed_delay_samples

    def _read_fifo_block(self, delay: int) -> np.ndarray:
        start = (self._w_idx - delay - self.hop) & self._fifo_mask
        idxs = (start + np.arange(self.hop)) & self._fifo_mask
        return self._far_fifo[idxs]

    def ingest_far_and_analyze(self, far_hop: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
        f_arr = np.asarray(far_hop, dtype=np.float64)
        w = self._w_idx
        idxs = (w + np.arange(self.hop)) & self._fifo_mask
        self._far_fifo[idxs] = f_arr
        self._w_idx = (w + self.hop) & self._fifo_mask

        if self.tdc is not None:
            target_delay = max(0, self.est_delay_samples - self.causal_margin_samples)
        else:
            target_delay = self.fixed_delay_samples
        target_delay = min(target_delay, self._fifo_cap - self.hop)

        prev_delay = self.applied_delay_samples
        delay_changed = target_delay != prev_delay
        is_first_lock = delay_changed and (prev_delay == 0)

        if target_delay == 0 and not delay_changed:
            far_aligned = f_arr
        elif delay_changed:
            s_old = self._read_fifo_block(prev_delay)
            s_new = self._read_fifo_block(target_delay)
            far_aligned = (1.0 - self._ramp) * s_old + self._ramp * s_new
            self.applied_delay_samples = target_delay
        else:
            far_aligned = self._read_fifo_block(target_delay)

        X_far_al = self._far_stft.analyze(far_aligned)[:, 0]
        if self.tdc is not None:
            # Keep raw far STFT continuously updated so TDC unlock/divergence never sees stale history
            X_far_raw = self._raw_far_stft.analyze(f_arr)[:, 0]
        else:
            X_far_raw = X_far_al
        return X_far_al, X_far_raw, delay_changed, is_first_lock

    def update_online_tdc(self, X_far_raw: np.ndarray, X_mic0: np.ndarray, far_hop: np.ndarray, mic0_hop: np.ndarray) -> int:
        if self.tdc is None:
            return self.est_delay_samples
        self.est_delay_samples = self.tdc.process_spectrum(X_far_raw, X_mic0, far_hop, mic0_hop)
        return self.est_delay_samples

    def feedback_erle(self, erle_db: float, coh_ex: float) -> None:
        if self.tdc is not None:
            self.tdc.feedback_erle(erle_db, coh_ex)


def _erb_bounds(num_bins: int, nfft: int, fs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = fs / float(nfft)
    freqs = np.arange(num_bins, dtype=np.float64) * df
    half = ERB_A_HZ * (ERB_B_PER_HZ * freqs + 1.0) / (2.0 * df)
    k = np.arange(num_bins)
    lo = np.clip(np.round(k - half), 0, num_bins - 1).astype(np.int64)
    hi = np.clip(np.round(k + half), 0, num_bins - 1).astype(np.int64) + 1
    return lo, hi, (hi - lo).astype(np.float64)


class MultiChannelKalmanLinearAEC:
    """Vectorized M-mic UnifiedKalman linear AEC matching bf/aec.py & sk_afe_kalman.c."""

    def __init__(self, num_mics: int = 2, fs: float = 16000.0, nfft: int = 512, hop: int = 256, num_partitions: int = 6) -> None:
        self.num_mics = int(num_mics)
        self.fs = float(fs)
        self.nfft = int(nfft)
        self.hop = int(hop)
        self.num_bins = self.nfft // 2 + 1
        self.L = int(num_partitions)
        self.prior_total = 3.0
        self.drift_ratio = 2.0e-2
        self.drift_floor_part = 0.02 / float(self.L)

        w_lag = 10.0 ** (SABINE_DECAY_EXP * np.arange(self.L, dtype=np.float64) * (float(self.hop) / self.fs) / 0.60)
        self.p0_vec = (self.prior_total * w_lag / np.sum(w_lag)).astype(REAL_DTYPE)[:, None]
        self.epc_q_vec = (0.10 * self.p0_vec).astype(REAL_DTYPE)
        self.r_fall_alpha = 1.0 - float(math.exp(-float(self.hop) / (self.fs * 0.1)))
        self.r_rise_alpha = 0.35
        self.r_epc_release = 0.35
        self.coh_alpha = float(math.exp(-float(self.hop) / (self.fs * 0.5)))
        self.epc_coh_alpha = float(math.exp(-float(self.hop) / (self.fs * 0.16)))
        self.epc_null_bias = NULL_DOF_FACTOR * (1.0 - self.epc_coh_alpha) / (1.0 + self.epc_coh_alpha)
        self._inv_one_minus_g0 = REAL_DTYPE(1.0 / (1.0 - self.epc_null_bias))
        self.erb_lo, self.erb_hi, self.erb_width = _erb_bounds(self.num_bins, self.nfft, self.fs)
        self._inv_erb_width = (1.0 / self.erb_width).astype(REAL_DTYPE)
        self._cs_buf = np.zeros((self.num_mics, self.num_bins + 1), dtype=np.float64)
        self._cs_1d = np.zeros(self.num_bins + 1, dtype=np.float64)

        self.xt = np.zeros((self.L, self.num_bins), dtype=COMPLEX_DTYPE)
        self.xt_pow = np.zeros((self.L, self.num_bins), dtype=REAL_DTYPE)
        self.h = np.zeros((self.num_mics, self.L, self.num_bins), dtype=COMPLEX_DTYPE)
        self.p = np.zeros((self.num_mics, self.L, self.num_bins), dtype=REAL_DTYPE)
        self.cdx = np.zeros((self.num_mics, self.num_bins), dtype=COMPLEX_DTYPE)
        self.pd = np.zeros((self.num_mics, self.num_bins), dtype=REAL_DTYPE)
        self.px_slow = np.zeros(self.num_bins, dtype=REAL_DTYPE)
        self.rex = np.zeros((self.num_mics, self.num_bins), dtype=COMPLEX_DTYPE)
        self.pe_sm = np.zeros((self.num_mics, self.num_bins), dtype=REAL_DTYPE)
        self.px_fast = np.zeros(self.num_bins, dtype=REAL_DTYPE)
        self.R: Optional[np.ndarray] = None
        self.head: int = 0
        self.frame: int = 0
        self._jump_hold: int = 0
        self.smoothed_erle_db: float = TDC_INIT_ERLE_DB
        self.last_coh_ex: float = 0.0
        self.reset()

    def reset(self) -> None:
        self.xt.fill(0.0)
        self.xt_pow.fill(0.0)
        self.h.fill(0.0)
        self.p[:] = self.p0_vec[None, :, :]
        self.cdx.fill(0.0)
        self.pd.fill(0.0)
        self.px_slow.fill(0.0)
        self.rex.fill(0.0)
        self.pe_sm.fill(0.0)
        self.px_fast.fill(0.0)
        self.R = None
        self.head = 0
        self.frame = 0
        self._jump_hold = 0
        self.smoothed_erle_db = TDC_INIT_ERLE_DB
        self.last_coh_ex = 0.0

    def handle_delay_jump(self, is_first_lock: bool = True) -> None:
        if is_first_lock:
            self.h.fill(0.0)
        else:
            self.h *= np.float32(0.70)
        self.p[:] = self.p0_vec[None, :, :]
        self._jump_hold = 1

    def _erb_sum_mch(self, v: np.ndarray) -> np.ndarray:
        if v.ndim == 1:
            self._cs_1d[0] = 0.0
            np.cumsum(v, axis=-1, dtype=np.float64, out=self._cs_1d[1:])
            return (self._cs_1d[self.erb_hi] - self._cs_1d[self.erb_lo]).astype(REAL_DTYPE)
        self._cs_buf[:, 0] = 0.0
        np.cumsum(v, axis=-1, dtype=np.float64, out=self._cs_buf[:, 1:])
        return (self._cs_buf[:, self.erb_hi] - self._cs_buf[:, self.erb_lo]).astype(REAL_DTYPE)

    def _erb_mean_mch(self, v: np.ndarray) -> np.ndarray:
        return (self._erb_sum_mch(v) * self._inv_erb_width).astype(REAL_DTYPE)

    def _step_core(self, X_far_f: np.ndarray, D_mic_fm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xt = np.asarray(X_far_f, dtype=COMPLEX_DTYPE)
        dt = np.asarray(D_mic_fm, dtype=COMPLEX_DTYPE).T  # (M, F)

        self.frame += 1
        # In-place L1-cache lag shift (eliminates ring fancy-index copy every frame)
        if self.L > 1:
            self.xt[1:] = self.xt[:-1]
            self.xt_pow[1:] = self.xt_pow[:-1]
        self.xt[0] = xt
        xp = _cpow(xt)
        self.xt_pow[0] = xp

        xt_lags = self.xt
        xt_pow_lags = self.xt_pow

        echo_hat = np.sum(self.h * xt_lags[None, :, :], axis=1)
        e_prior = dt - echo_hat
        ep = _cpow(e_prior)

        xt_conj = np.conj(xt)
        ac = REAL_DTYPE(self.coh_alpha)
        one_m_ac = REAL_DTYPE(1.0 - self.coh_alpha)
        dt_pow = _cpow(dt)
        self.cdx = ac * self.cdx + one_m_ac * (dt * xt_conj[None, :])
        self.pd = ac * self.pd + one_m_ac * dt_pow
        self.px_slow = ac * self.px_slow + one_m_ac * xp
        if self.frame == 1:
            rho_dx = np.zeros((self.num_mics, self.num_bins), dtype=REAL_DTYPE)
        else:
            rho_dx = np.minimum(_cpow(self.cdx) / np.maximum(self.pd * self.px_slow[None, :], REALMIN), REAL_DTYPE(1.0))

        af = REAL_DTYPE(self.epc_coh_alpha)
        one_m_af = REAL_DTYPE(1.0 - self.epc_coh_alpha)
        self.rex = af * self.rex + one_m_af * (e_prior * xt_conj[None, :])
        self.pe_sm = af * self.pe_sm + one_m_af * ep
        self.px_fast = xp.copy() if self.frame == 1 else (af * self.px_fast + one_m_af * xp)
        if self.frame == 1:
            raw_ex = np.zeros((self.num_mics, self.num_bins), dtype=REAL_DTYPE)
            g_loc = np.zeros((self.num_mics, self.num_bins), dtype=REAL_DTYPE)
        else:
            raw_ex = np.minimum(_cpow(self.rex) / np.maximum(self.pe_sm * self.px_fast[None, :], REALMIN), REAL_DTYPE(1.0))
            erb_px = np.maximum(self._erb_sum_mch(self.px_fast), REALMIN)
            erb_ex = self._erb_sum_mch(self.px_fast[None, :] * raw_ex) / erb_px[None, :]
            g0 = REAL_DTYPE(self.epc_null_bias)
            inv_g = self._inv_one_minus_g0
            g_bin = np.maximum((raw_ex - g0) * inv_g, REAL_DTYPE(0.0))
            g_bin *= g_bin
            g_erb = np.maximum((erb_ex - g0) * inv_g, REAL_DTYPE(0.0))
            g_erb *= g_erb
            g_loc = np.maximum(g_bin, g_erb)

        h_pow = _cpow(self.h)
        h_tot = np.sum(h_pow, axis=1)
        p_ceil = np.maximum(REAL_DTYPE(self.prior_total), h_tot)
        q = (
            REAL_DTYPE(self.drift_ratio) * np.maximum(h_pow, REAL_DTYPE(self.drift_floor_part) * h_tot[:, None, :])
            + self.epc_q_vec[None, :, :] * g_loc[:, None, :]
        )
        p_prior = self.p + q * np.maximum(REAL_DTYPE(1.0) - self.p / p_ceil[:, None, :], REAL_DTYPE(0.0))
        pred_err = np.sum(p_prior * xt_pow_lags[None, :, :], axis=1)

        nflr = REAL_DTYPE(NOISE_REL_FLOOR) * np.mean(dt_pow, axis=-1, keepdims=True) + REAL_DTYPE(REALMIN)
        rho_eff = np.maximum(rho_dx, g_loc)
        one_m_rho = REAL_DTYPE(1.0) - rho_eff
        nm = one_m_rho * ep + nflr
        if self.R is None:
            self.R = nm.copy()
        else:
            l_fall = REAL_DTYPE(self.r_fall_alpha) + REAL_DTYPE(self.r_epc_release) * g_loc
            lr = np.where(nm > self.R, REAL_DTYPE(self.r_rise_alpha), l_fall)
            self.R = (REAL_DTYPE(1.0) - lr) * self.R + lr * nm
        self.R = np.maximum(self.R, nflr)
        r_eff = np.maximum(self.R, one_m_rho * self._erb_mean_mch(ep))

        denom = pred_err + r_eff
        floor_d = np.maximum(REAL_DTYPE(EPS) * np.max(denom, axis=-1, keepdims=True), REAL_DTYPE(REALMIN))
        inv_denom = REAL_DTYPE(1.0) / np.maximum(denom, floor_d)
        if self._jump_hold > 0:
            self._jump_hold -= 1
        else:
            e_norm = e_prior * inv_denom
            alpha = p_prior * inv_denom[:, None, :]
            self.h = self.h + (p_prior * e_norm[:, None, :]) * np.conj(xt_lags)[None, :, :]
            self.p = np.maximum(p_prior * (REAL_DTYPE(1.0) - alpha * xt_pow_lags[None, :, :]), REAL_DTYPE(0.0))

        sum_px = float(np.sum(xp))
        sum_pd0 = float(np.sum(dt_pow[0]))
        sum_pe0 = float(np.sum(ep[0]))
        far_active = sum_px > 1.0e-5
        if far_active and sum_pd0 > 1.0e-7:
            inst_erle = max(-10.0, 10.0 * math.log10((sum_pd0 + 1.0e-9) / (sum_pe0 + 1.0e-9)))
            self.smoothed_erle_db = 0.90 * self.smoothed_erle_db + 0.10 * inst_erle
        excited = self.px_fast > 1.0e-6
        coh_ex_m0 = float(np.mean(raw_ex[0, excited])) if np.any(excited) else 0.0
        self.last_coh_ex = coh_ex_m0 if far_active else 0.0
        return e_prior.T, echo_hat.T, pred_err.T, r_eff.T

    def step(self, X_far_f: np.ndarray, D_mic_fm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e_p, y_h, p_e, r_e = self._step_core(X_far_f, D_mic_fm)
        return (
            e_p.astype(np.complex128),
            y_h.astype(np.complex128),
            p_e.astype(np.float64),
            r_e.astype(np.float64),
        )


@dataclass
class FrontEndClipOutput:
    """Extracted DSP-aligned fixed-point NN inputs and complex linear residual spectrum."""

    erb_q8: np.ndarray        # (T, 32, 4) int16
    lf_q8: np.ndarray         # (T, 48, 3) int16
    e_sp: np.ndarray          # (T, 257) complex64 (linear Kalman + DS residual)
    linear_pcm: np.ndarray    # (N,) float32 (exact latency-compensated linear AEC+DS waveform)
    tdc_delay_samples: int
    tdc_locked: bool


class UniversalResNNFeatureExtractor:
    """Front-end- and geometry-decoupled fixed-point Q8 feature extractor for Dual-Path RES-NN.

    Takes only STFT spectra ``E_sp`` (required), plus optional ``Y_hat`` (linear AEC echo estimate),
    ``X_far`` (far-end reference), and ``eta_spatial`` (phase-aligned spatial coherence in [0, 1]).
    Outputs exact HiFi3 integer ``erb_q8 (32, 4)`` and ``lf_q8 (48, 3)``:
      - ``erb[:, 0]``, ``lf[:, 0]``: causal CMN-normalized ``log2(|E_sp|^2)`` in Q8
      - ``erb[:, 1]``, ``lf[:, 1]``: scale-invariant ``log2(|Y_hat|^2 / |E_sp|^2)`` in Q8
      - ``erb[:, 2]``: scale-invariant residual-to-far squared coherence ``gamma^2_EX`` in Q8 [0, 256]
      - ``erb[:, 3]``, ``lf[:, 2]``: spatial target coherence ``eta`` in Q8 [0, 256] (neutral 128 when None)
    """

    def __init__(
        self,
        dsp_cfg: Optional[AudioDSPConfig] = None,
        layout: Optional[ErbBandLayout] = None,
    ) -> None:
        self.cfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
        self.layout = build_erb_layout(self.cfg.sample_rate, self.cfg.fft_size) if layout is None else layout
        frame_s = float(self.cfg.hop_size) / float(self.cfg.sample_rate)
        self._alpha_coh = float(math.exp(-frame_s / max(self.cfg.coherence_tau_s, 1.0e-3)))
        self._cmn_alpha_q15 = int(round(math.exp(-frame_s / max(self.cfg.cmn_tau_s, 1.0e-2)) * 32768.0))
        n_bins = self.cfg.active_bins
        self._s_ee = np.zeros(n_bins, dtype=np.float64)
        self._s_xx = np.zeros(n_bins, dtype=np.float64)
        self._s_ex = np.zeros(n_bins, dtype=np.complex128)
        self._coh_init = False
        self._cmn_mu_q8: int = 0
        self._cmn_init = False

    def reset(self) -> None:
        self._s_ee.fill(0.0)
        self._s_xx.fill(0.0)
        self._s_ex.fill(0.0)
        self._coh_init = False
        self._cmn_mu_q8 = 0
        self._cmn_init = False

    def _to_q18(self, power_f64: np.ndarray) -> np.ndarray:
        return np.clip(np.round(power_f64[: self.cfg.active_bins] * Q18_SCALE), 0.0, float(Q18_MAX)).astype(np.uint32)

    def extract_frame(
        self,
        E_sp: np.ndarray,
        Y_hat: Optional[np.ndarray] = None,
        X_far: Optional[np.ndarray] = None,
        eta_spatial: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract one frame of fixed-point ``(erb_q8 (32, 4), lf_q8 (48, 3))`` from generic STFT spectra."""
        n_bins = self.cfg.active_bins
        e_b = np.asarray(E_sp[:n_bins], dtype=np.complex128)
        pe_bin = e_b.real * e_b.real + e_b.imag * e_b.imag

        if Y_hat is not None:
            y_b = np.asarray(Y_hat[:n_bins], dtype=np.complex128)
            py_bin = y_b.real * y_b.real + y_b.imag * y_b.imag
        else:
            py_bin = np.zeros(n_bins, dtype=np.float64)

        if X_far is not None:
            x_b = np.asarray(X_far[:n_bins], dtype=np.complex128)
            px_bin = x_b.real * x_b.real + x_b.imag * x_b.imag
            ex_bin = e_b * np.conj(x_b)
            if not self._coh_init:
                self._s_ee[:] = pe_bin
                self._s_xx[:] = px_bin
                self._s_ex[:] = ex_bin
                self._coh_init = True
            else:
                a = self._alpha_coh
                b = 1.0 - a
                self._s_ee = a * self._s_ee + b * pe_bin
                self._s_xx = a * self._s_xx + b * px_bin
                self._s_ex = a * self._s_ex + b * ex_bin
            den = self._s_ee * self._s_xx
            num = self._s_ex.real * self._s_ex.real + self._s_ex.imag * self._s_ex.imag
            valid = (den > 1.0e-18) & (self._s_xx > 1.0e-12)
            coh_ex_bin = np.clip(
                np.divide(num, den, out=np.zeros(n_bins, dtype=np.float64), where=valid),
                0.0,
                1.0,
            )
        else:
            coh_ex_bin = np.zeros(n_bins, dtype=np.float64)

        if eta_spatial is None:
            eta_bin = np.full(n_bins, 0.5, dtype=np.float64)
        else:
            eta_bin = np.clip(np.asarray(eta_spatial[:n_bins], dtype=np.float64), 0.0, 1.0)

        pe_q18 = self._to_q18(pe_bin)
        py_q18 = self._to_q18(py_bin)
        coh_ex_q15 = np.clip(np.round(coh_ex_bin * 32767.0), 0.0, 32767.0).astype(np.int16)
        eta_q15 = np.clip(np.round(eta_bin * 32767.0), 0.0, 32767.0).astype(np.int16)

        pe_erb_q18 = self.layout.pool_power_q18(pe_q18)
        py_erb_q18 = self.layout.pool_power_q18(py_q18)
        coh_ex_erb_q15 = self.layout.pool_q15(coh_ex_q15)
        eta_erb_q15 = self.layout.pool_q15(eta_q15)

        log_pe_erb = log2_u32_q8(pe_erb_q18, self.cfg.q18_shift)
        log_py_erb = log2_u32_q8(py_erb_q18, self.cfg.q18_shift)

        frame_mean_q8 = int(np.sum(log_pe_erb, dtype=np.int64) // self.layout.num_bands)
        if not self._cmn_init:
            if int(np.max(pe_erb_q18)) > 0:
                self._cmn_mu_q8 = frame_mean_q8
                self._cmn_init = True
        else:
            a_q15 = self._cmn_alpha_q15
            self._cmn_mu_q8 = int((a_q15 * self._cmn_mu_q8 + (32768 - a_q15) * frame_mean_q8 + 16384) >> 15)

        erb_q8 = np.empty((self.layout.num_bands, 4), dtype=np.int16)
        erb_q8[:, 0] = np.clip(log_pe_erb - self._cmn_mu_q8, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        erb_q8[:, 1] = np.clip(log_py_erb - log_pe_erb, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        erb_q8[:, 2] = ((coh_ex_erb_q15.astype(np.int32) + 64) >> 7).astype(np.int16)
        erb_q8[:, 3] = ((eta_erb_q15.astype(np.int32) + 64) >> 7).astype(np.int16)

        k_lf = self.layout.num_lf_bins
        log_pe_lf = log2_u32_q8(pe_q18[:k_lf], self.cfg.q18_shift)
        log_py_lf = log2_u32_q8(py_q18[:k_lf], self.cfg.q18_shift)
        lf_q8 = np.empty((k_lf, 3), dtype=np.int16)
        lf_q8[:, 0] = np.clip(log_pe_lf - self._cmn_mu_q8, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        lf_q8[:, 1] = np.clip(log_py_lf - log_pe_lf, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        lf_q8[:, 2] = ((eta_q15[:k_lf].astype(np.int32) + 64) >> 7).astype(np.int16)
        return erb_q8, lf_q8

    def extract_sequence(
        self,
        E_sp_seq: np.ndarray,
        Y_hat_seq: Optional[np.ndarray] = None,
        X_far_seq: Optional[np.ndarray] = None,
        eta_spatial_seq: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized clip-level feature extraction (0 LSB bit-exact to frame-by-frame ``extract_frame``)."""
        self.reset()
        n_bins = self.cfg.active_bins
        e_b = np.asarray(E_sp_seq[:, :n_bins], dtype=np.complex128)
        n_frames = e_b.shape[0]
        if n_frames == 0:
            return (
                np.zeros((0, self.layout.num_bands, 4), dtype=np.int16),
                np.zeros((0, self.layout.num_lf_bins, 3), dtype=np.int16),
            )

        pe_bin = e_b.real * e_b.real + e_b.imag * e_b.imag
        if Y_hat_seq is not None:
            y_b = np.asarray(Y_hat_seq[:, :n_bins], dtype=np.complex128)
            py_bin = y_b.real * y_b.real + y_b.imag * y_b.imag
        else:
            py_bin = np.zeros((n_frames, n_bins), dtype=np.float64)

        if X_far_seq is not None:
            x_b = np.asarray(X_far_seq[:, :n_bins], dtype=np.complex128)
            px_bin = x_b.real * x_b.real + x_b.imag * x_b.imag
            ex_bin = e_b * np.conj(x_b)
            s_ee = _ema_1d_c(pe_bin, self._alpha_coh)
            s_xx = _ema_1d_c(px_bin, self._alpha_coh)
            s_ex_r = _ema_1d_c(ex_bin.real, self._alpha_coh)
            s_ex_i = _ema_1d_c(ex_bin.imag, self._alpha_coh)
            self._s_ee[:] = s_ee[-1]
            self._s_xx[:] = s_xx[-1]
            self._s_ex[:] = s_ex_r[-1] + 1j * s_ex_i[-1]
            self._coh_init = True
            den = s_ee * s_xx
            num = s_ex_r * s_ex_r + s_ex_i * s_ex_i
            valid = (den > 1.0e-18) & (s_xx > 1.0e-12)
            coh_ex_bin = np.clip(
                np.divide(num, den, out=np.zeros((n_frames, n_bins), dtype=np.float64), where=valid),
                0.0,
                1.0,
            )
        else:
            coh_ex_bin = np.zeros((n_frames, n_bins), dtype=np.float64)

        if eta_spatial_seq is None:
            eta_bin = np.full((n_frames, n_bins), 0.5, dtype=np.float64)
        else:
            eta_bin = np.clip(np.asarray(eta_spatial_seq[:, :n_bins], dtype=np.float64), 0.0, 1.0)

        pe_q18 = np.clip(np.round(pe_bin * Q18_SCALE), 0.0, float(Q18_MAX)).astype(np.uint32)
        py_q18 = np.clip(np.round(py_bin * Q18_SCALE), 0.0, float(Q18_MAX)).astype(np.uint32)
        coh_ex_q15 = np.clip(np.round(coh_ex_bin * 32767.0), 0.0, 32767.0).astype(np.int16)
        eta_q15 = np.clip(np.round(eta_bin * 32767.0), 0.0, 32767.0).astype(np.int16)

        pe_erb_q18 = self.layout.pool_power_q18(pe_q18)
        py_erb_q18 = self.layout.pool_power_q18(py_q18)
        coh_ex_erb_q15 = self.layout.pool_q15(coh_ex_q15)
        eta_erb_q15 = self.layout.pool_q15(eta_q15)

        log_pe_erb = log2_u32_q8(pe_erb_q18, self.cfg.q18_shift)
        log_py_erb = log2_u32_q8(py_erb_q18, self.cfg.q18_shift)

        # Bit-exact integer causal CMN tracker over T frames
        frame_means = (np.sum(log_pe_erb, axis=1, dtype=np.int64) // self.layout.num_bands).tolist()
        max_pes = np.max(pe_erb_q18, axis=1).tolist()
        cmn_mu = np.empty(n_frames, dtype=np.int32)
        mu = 0
        inited = False
        a_q15 = self._cmn_alpha_q15
        one_m_a = 32768 - a_q15
        for t in range(n_frames):
            fm = frame_means[t]
            if not inited:
                if max_pes[t] > 0:
                    mu = fm
                    inited = True
            else:
                mu = (a_q15 * mu + one_m_a * fm + 16384) >> 15
            cmn_mu[t] = mu
        self._cmn_mu_q8 = mu
        self._cmn_init = inited

        erb_q8 = np.empty((n_frames, self.layout.num_bands, 4), dtype=np.int16)
        erb_q8[:, :, 0] = np.clip(log_pe_erb - cmn_mu[:, None], FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        erb_q8[:, :, 1] = np.clip(log_py_erb - log_pe_erb, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        erb_q8[:, :, 2] = ((coh_ex_erb_q15.astype(np.int32) + 64) >> 7).astype(np.int16)
        erb_q8[:, :, 3] = ((eta_erb_q15.astype(np.int32) + 64) >> 7).astype(np.int16)

        k_lf = self.layout.num_lf_bins
        log_pe_lf = log2_u32_q8(pe_q18[:, :k_lf], self.cfg.q18_shift)
        log_py_lf = log2_u32_q8(py_q18[:, :k_lf], self.cfg.q18_shift)
        lf_q8 = np.empty((n_frames, k_lf, 3), dtype=np.int16)
        lf_q8[:, :, 0] = np.clip(log_pe_lf - cmn_mu[:, None], FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        lf_q8[:, :, 1] = np.clip(log_py_lf - log_pe_lf, FEAT_Q8_MIN, FEAT_Q8_MAX).astype(np.int16)
        lf_q8[:, :, 2] = ((eta_q15[:, :k_lf].astype(np.int32) + 64) >> 7).astype(np.int16)
        return erb_q8, lf_q8


class DspFrontEnd:
    """Linear front-end (HPF -> TDC -> 1/2-ch Kalman -> Linear DS) feeding UniversalResNNFeatureExtractor."""

    def __init__(
        self,
        dsp_cfg: Optional[AudioDSPConfig] = None,
        layout: Optional[ErbBandLayout] = None,
        tdc_mode: str = "online",
        fixed_delay_samples: int = 0,
        num_mics: int = 2,
    ) -> None:
        self.cfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
        self.layout = build_erb_layout(self.cfg.sample_rate, self.cfg.fft_size) if layout is None else layout
        self.num_mics = int(num_mics)
        self.tdc_mode = tdc_mode

        self.far_hpf = CausalHPF(self.cfg.highpass_hz, float(self.cfg.sample_rate), num_channels=1)
        self.mic_hpf = CausalHPF(self.cfg.highpass_hz, float(self.cfg.sample_rate), num_channels=self.num_mics)
        self.mic_stft = StreamingSTFT(self.cfg.sample_rate, self.cfg.fft_size, self.cfg.hop_size, num_mics=self.num_mics)
        self.aligner = CausalReferenceAligner(
            fs=self.cfg.sample_rate,
            nfft=self.cfg.fft_size,
            hop=self.cfg.hop_size,
            tdc_mode=tdc_mode,
            ref_delay_samples=fixed_delay_samples,
            max_ref_delay_samples=self.cfg.max_delay_samples,
            causal_margin_samples=self.cfg.causal_margin_samples,
        )
        self.aec = MultiChannelKalmanLinearAEC(
            num_mics=self.num_mics,
            fs=float(self.cfg.sample_rate),
            nfft=self.cfg.fft_size,
            hop=self.cfg.hop_size,
            num_partitions=self.cfg.kalman_partitions,
        )
        self.feature_extractor = UniversalResNNFeatureExtractor(dsp_cfg=self.cfg, layout=self.layout)

        frame_s = float(self.cfg.hop_size) / float(self.cfg.sample_rate)
        self._alpha_psd = float(math.exp(-frame_s / max(self.cfg.psd_tau_s, 1.0e-3)))
        self._p_mic0 = np.zeros(self.cfg.active_bins, dtype=np.float64)
        self._p_mic1 = np.zeros(self.cfg.active_bins, dtype=np.float64)
        self._re_c01 = np.zeros(self.cfg.active_bins, dtype=np.float64)
        self._psd_init = False
        self.reset()

    def reset(self) -> None:
        self.far_hpf.reset()
        self.mic_hpf.reset()
        self.mic_stft.reset()
        self.aligner.reset()
        self.aec.reset()
        self.feature_extractor.reset()
        self._p_mic0.fill(0.0)
        self._p_mic1.fill(0.0)
        self._re_c01.fill(0.0)
        self._psd_init = False

    def process_frame(
        self,
        far_hop: np.ndarray,
        mic_hop: np.ndarray,
        *,
        flush: bool = False,
        bypass_aec: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Process one 256-sample hop -> ``(erb_q8 (32,4), lf_q8 (48,3), e_sp (257,), linear_out (256,))``."""
        f_in = np.asarray(far_hop, dtype=np.float64).reshape(-1)
        m_in = np.asarray(mic_hop, dtype=np.float64)
        if m_in.ndim == 1:
            m_in = m_in[:, None]

        far_hp = self.far_hpf.process(f_in, flush=flush)
        mic_hp = self.mic_hpf.process(m_in, flush=flush)
        D_mic = self.mic_stft.analyze(mic_hp)  # (257, M)

        self.aligner.feedback_erle(self.aec.smoothed_erle_db, self.aec.last_coh_ex)
        X_far, X_far_raw, delay_changed, is_first_lock = self.aligner.ingest_far_and_analyze(far_hp)
        if delay_changed and not bypass_aec:
            self.aec.handle_delay_jump(is_first_lock=is_first_lock)
        self.aligner.update_online_tdc(X_far_raw, D_mic[:, 0], far_hp, mic_hp[:, 0])

        if bypass_aec:
            E_prior = D_mic
            Y_hat: Optional[np.ndarray] = None
        else:
            E_prior, Y_hat, _, _ = self.aec.step(X_far, D_mic)

        n_bins = self.cfg.active_bins
        if self.num_mics >= 2:
            E_sp = 0.5 * (E_prior[:, 0] + E_prior[:, 1])
            Y_sp: Optional[np.ndarray] = 0.5 * (Y_hat[:, 0] + Y_hat[:, 1]) if Y_hat is not None else None

            p0 = (E_prior[:n_bins, 0].real ** 2 + E_prior[:n_bins, 0].imag ** 2)
            p1 = (E_prior[:n_bins, 1].real ** 2 + E_prior[:n_bins, 1].imag ** 2)
            re01 = (E_prior[:n_bins, 0].real * E_prior[:n_bins, 1].real + E_prior[:n_bins, 0].imag * E_prior[:n_bins, 1].imag)
            if not self._psd_init:
                self._p_mic0[:] = p0
                self._p_mic1[:] = p1
                self._re_c01[:] = re01
                self._psd_init = True
            else:
                a = self._alpha_psd
                b = 1.0 - a
                self._p_mic0 = a * self._p_mic0 + b * p0
                self._p_mic1 = a * self._p_mic1 + b * p1
                self._re_c01 = a * self._re_c01 + b * re01
            den = np.sqrt(np.maximum(self._p_mic0 * self._p_mic1, 0.0))
            r01 = np.divide(self._re_c01, den, out=np.zeros_like(den), where=den > 1.0e-18)
            eta01_bin: Optional[np.ndarray] = np.clip(0.5 + 0.5 * r01, 0.0, 1.0)
        else:
            E_sp = E_prior[:, 0]
            Y_sp = Y_hat[:, 0] if Y_hat is not None else None
            eta01_bin = None

        # Match EVB <35 Hz PDM drift & Nyquist clearing on both output spectrum and NN features
        E_sp_out = E_sp.copy()
        E_sp_out[0] = 0.0
        E_sp_out[1] = 0.0
        E_sp_out[self.cfg.num_freqs - 1] = 0.0
        if Y_sp is not None:
            Y_sp_out: Optional[np.ndarray] = Y_sp.copy()
            Y_sp_out[0] = 0.0
            Y_sp_out[1] = 0.0
            Y_sp_out[self.cfg.num_freqs - 1] = 0.0
        else:
            Y_sp_out = None

        erb_q8, lf_q8 = self.feature_extractor.extract_frame(
            E_sp=E_sp_out,
            Y_hat=Y_sp_out,
            X_far=X_far,
            eta_spatial=eta01_bin,
        )

        linear_out = self.mic_stft.synthesize(E_sp_out)
        return erb_q8, lf_q8, E_sp_out.astype(np.complex64), linear_out

    def process_clip(
        self,
        far: np.ndarray,
        mic_mch: np.ndarray,
        *,
        compensate_latency: bool = True,
        bypass_aec: bool = False,
        synthesize_pcm: bool = True,
    ) -> FrontEndClipOutput:
        """Vectorized clip processor (batch HPF/STFT/EMA/features; skips irfft when ``synthesize_pcm=False``)."""
        f_arr = np.asarray(far, dtype=np.float64).reshape(-1)
        m_arr = np.asarray(mic_mch, dtype=np.float64)
        if m_arr.ndim == 1:
            m_arr = m_arr[:, None]
        n_samples = len(m_arr)
        if n_samples == 0:
            return FrontEndClipOutput(
                erb_q8=np.zeros((0, self.layout.num_bands, 4), dtype=np.int16),
                lf_q8=np.zeros((0, self.layout.num_lf_bins, 3), dtype=np.int16),
                e_sp=np.zeros((0, self.cfg.num_freqs), dtype=np.complex64),
                linear_pcm=np.zeros(0, dtype=np.float32),
                tdc_delay_samples=0,
                tdc_locked=False,
            )

        far_fit = np.zeros(n_samples, dtype=np.float64)
        take = min(n_samples, len(f_arr))
        far_fit[:take] = f_arr[:take]

        self.reset()
        hop = self.cfg.hop_size
        nfft = self.cfg.fft_size
        n_chunks = (n_samples + hop - 1) // hop
        total_chunks = n_chunks + (1 if compensate_latency else 0)
        f_pad = np.zeros(total_chunks * hop, dtype=np.float64)
        m_pad = np.zeros((total_chunks * hop, self.num_mics), dtype=np.float64)
        f_pad[:n_samples] = far_fit
        m_pad[:n_samples] = m_arr[:, : self.num_mics]

        # 1. Batch HPF (bit-exact to streaming CausalHPF; flush chunk remains zeros)
        far_hp_all = np.zeros_like(f_pad)
        mic_hp_all = np.zeros_like(m_pad)
        if self.far_hpf.coeffs is not None:
            bf, af = self.far_hpf.coeffs
            far_hp_all[: n_chunks * hop] = lfilter(bf, af, f_pad[: n_chunks * hop], axis=0)
            bm, am = self.mic_hpf.coeffs  # type: ignore[misc]
            mic_hp_all[: n_chunks * hop] = lfilter(bm, am, m_pad[: n_chunks * hop], axis=0)
        else:
            far_hp_all[: n_chunks * hop] = f_pad[: n_chunks * hop]
            mic_hp_all[: n_chunks * hop] = m_pad[: n_chunks * hop]

        # 2. Batch mic STFT (bit-exact to StreamingSTFT.analyze)
        D_mic_all = _batch_stft_rfft(mic_hp_all, self.mic_stft.window, hop, nfft)  # (total_chunks, 257, M)

        # 3. Causal TDC aligner + linear Kalman AEC loop
        n_freqs = self.cfg.num_freqs
        E_prior_all = np.empty((total_chunks, n_freqs, self.num_mics), dtype=COMPLEX_DTYPE)
        Y_hat_all = None if bypass_aec else np.empty((total_chunks, n_freqs, self.num_mics), dtype=COMPLEX_DTYPE)
        X_far_all = np.empty((total_chunks, n_freqs), dtype=COMPLEX_DTYPE)

        for c in range(total_chunks):
            f_blk = far_hp_all[c * hop : (c + 1) * hop]
            m0_blk = mic_hp_all[c * hop : (c + 1) * hop, 0]
            D_c = D_mic_all[c]
            self.aligner.feedback_erle(self.aec.smoothed_erle_db, self.aec.last_coh_ex)
            X_far, X_far_raw, delay_changed, is_first_lock = self.aligner.ingest_far_and_analyze(f_blk)
            if delay_changed and not bypass_aec:
                self.aec.handle_delay_jump(is_first_lock=is_first_lock)
            self.aligner.update_online_tdc(X_far_raw, D_c[:, 0], f_blk, m0_blk)
            X_far_all[c] = X_far
            if bypass_aec:
                E_prior_all[c] = D_c
            else:
                e_p, y_h, _, _ = self.aec._step_core(X_far, D_c)
                E_prior_all[c] = e_p
                Y_hat_all[c] = y_h  # type: ignore[index]

        # 4. Vectorized DS beamforming, 2-mic spatial coherence EMA, and Q8 feature extraction
        n_bins = self.cfg.active_bins
        if self.num_mics >= 2:
            E_sp_all = 0.5 * (E_prior_all[:, :, 0] + E_prior_all[:, :, 1])
            Y_sp_seq: Optional[np.ndarray] = (
                0.5 * (Y_hat_all[:n_chunks, :, 0] + Y_hat_all[:n_chunks, :, 1]) if Y_hat_all is not None else None
            )
            e0 = E_prior_all[:n_chunks, :n_bins, 0].astype(np.complex128)
            e1 = E_prior_all[:n_chunks, :n_bins, 1].astype(np.complex128)
            p0 = e0.real * e0.real + e0.imag * e0.imag
            p1 = e1.real * e1.real + e1.imag * e1.imag
            re01 = e0.real * e1.real + e0.imag * e1.imag
            pm0 = _ema_1d_c(p0, self._alpha_psd)
            pm1 = _ema_1d_c(p1, self._alpha_psd)
            rc01 = _ema_1d_c(re01, self._alpha_psd)
            self._p_mic0[:] = pm0[-1]
            self._p_mic1[:] = pm1[-1]
            self._re_c01[:] = rc01[-1]
            self._psd_init = True
            den = np.sqrt(np.maximum(pm0 * pm1, 0.0))
            r01 = np.divide(rc01, den, out=np.zeros_like(den), where=den > 1.0e-18)
            eta01_seq: Optional[np.ndarray] = np.clip(0.5 + 0.5 * r01, 0.0, 1.0)
        else:
            E_sp_all = E_prior_all[:, :, 0]
            Y_sp_seq = Y_hat_all[:n_chunks, :, 0] if Y_hat_all is not None else None
            eta01_seq = None

        E_sp_out = E_sp_all.copy()
        E_sp_out[:, 0] = 0.0
        E_sp_out[:, 1] = 0.0
        E_sp_out[:, n_freqs - 1] = 0.0
        if Y_sp_seq is not None:
            Y_sp_out_seq: Optional[np.ndarray] = Y_sp_seq.copy()
            Y_sp_out_seq[:, 0] = 0.0
            Y_sp_out_seq[:, 1] = 0.0
            Y_sp_out_seq[:, n_freqs - 1] = 0.0
        else:
            Y_sp_out_seq = None

        erb_q8, lf_q8 = self.feature_extractor.extract_sequence(
            E_sp_seq=E_sp_out[:n_chunks],
            Y_hat_seq=Y_sp_out_seq,
            X_far_seq=X_far_all[:n_chunks],
            eta_spatial_seq=eta01_seq,
        )

        if synthesize_pcm:
            time_wins = np.fft.irfft(E_sp_out.astype(np.complex128), n=nfft, axis=1) * self.mic_stft.window[None, :]
            out_full = np.zeros((total_chunks + 1) * hop, dtype=np.float64)
            out_full[: total_chunks * hop] += time_wins[:, :hop].reshape(-1)
            out_full[hop : (total_chunks + 1) * hop] += time_wins[:, hop:].reshape(-1)
            linear_pcm = (
                out_full[hop : hop + n_samples].astype(np.float32)
                if compensate_latency
                else out_full[:n_samples].astype(np.float32)
            )
        else:
            linear_pcm = np.zeros(0, dtype=np.float32)

        tdc_locked = bool(self.aligner.tdc.locked) if self.aligner.tdc is not None else True
        return FrontEndClipOutput(
            erb_q8=erb_q8,
            lf_q8=lf_q8,
            e_sp=E_sp_out[:n_chunks].astype(np.complex64),
            linear_pcm=linear_pcm,
            tdc_delay_samples=int(self.aligner.est_delay_samples),
            tdc_locked=tdc_locked,
        )


def synthesize_from_spectra(
    e_sp: np.ndarray,
    gains: np.ndarray,
    dsp_cfg: Optional[AudioDSPConfig] = None,
    n_samples: Optional[int] = None,
) -> np.ndarray:
    """Apply real gains ``(T, 257)`` to complex spectra ``(T, 257)`` and WOLA-synthesize to float32."""
    cfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    stft = StreamingSTFT(cfg.sample_rate, cfg.fft_size, cfg.hop_size, num_mics=1)
    y_spec = np.asarray(e_sp, dtype=np.complex128) * np.asarray(gains, dtype=np.float64)
    y_spec[:, 0] = 0.0
    y_spec[:, 1] = 0.0
    y_spec[:, -1] = 0.0

    blocks = [stft.synthesize(y_spec[t]) for t in range(len(y_spec))]
    blocks.append(stft.synthesize(np.zeros(cfg.num_freqs, dtype=np.complex128)))
    full = np.concatenate(blocks)
    hop = cfg.hop_size
    if n_samples is None:
        return full[hop:].astype(np.float32)
    return full[hop : hop + n_samples].astype(np.float32)
