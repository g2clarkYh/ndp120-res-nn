"""Pure-integer (int8/int16/int32 NumPy, zero float inside NN) HiFi3 reference emulator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .band_layout import ErbBandLayout
from .config import ModelConfig
from .model import ResNNDualPathGru
from .quant import LUT_INTERVALS, LUT_X_MAX_Q11, Q15_ONE, Q15_UNIT, SIGMOID_LUT_Q15_NP, TANH_LUT_Q15_NP


@dataclass(frozen=True)
class QuantLayerWeights:
    w_i8: np.ndarray   # (out, in) int8
    b_i16: np.ndarray  # (out,) int16
    w_q: int
    rshift: int


@dataclass(frozen=True)
class ExportedWeights:
    """Complete integer-only HiFi3 weight bundle extracted from a trained ResNNDualPathGru."""

    mcfg: ModelConfig
    layout: ErbBandLayout
    sb_in: QuantLayerWeights
    sb_gru_ih: QuantLayerWeights
    sb_gru_hh: QuantLayerWeights
    sb_proj_groups: Tuple[QuantLayerWeights, ...]
    lf_enc: QuantLayerWeights
    fb_gru_ih: QuantLayerWeights
    fb_gru_hh: QuantLayerWeights
    erb_head: QuantLayerWeights
    lf_head: QuantLayerWeights
    vad_head: QuantLayerWeights


def extract_exported_weights(model: ResNNDualPathGru) -> ExportedWeights:
    """Extract all quantized INT8 weights, INT16 biases, and shift exponents from ``model``."""
    def _q(lin) -> QuantLayerWeights:
        w, b, wq, rsh = lin.export_quantized()
        return QuantLayerWeights(w_i8=w, b_i16=b, w_q=wq, rshift=rsh)

    return ExportedWeights(
        mcfg=model.mcfg,
        layout=model.layout,
        sb_in=_q(model.sb_in),
        sb_gru_ih=_q(model.sb_gru.ih),
        sb_gru_hh=_q(model.sb_gru.hh),
        sb_proj_groups=tuple(_q(g) for g in model.sb_proj_groups),
        lf_enc=_q(model.lf_enc),
        fb_gru_ih=_q(model.fb_gru.ih),
        fb_gru_hh=_q(model.fb_gru.hh),
        erb_head=_q(model.erb_head),
        lf_head=_q(model.lf_head),
        vad_head=_q(model.vad_head),
    )


def _sat16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int16)


def _linear_int(x_i16: np.ndarray, layer: QuantLayerWeights) -> np.ndarray:
    """Exact int16 x int8 -> int32 MAC -> rounded right shift -> int16 saturation."""
    x64 = x_i16.astype(np.int64)
    w64 = layer.w_i8.astype(np.int64)
    b64 = layer.b_i16.astype(np.int64)
    rsh = int(layer.rshift)
    acc = x64 @ w64.T + (b64 << rsh)
    # Check HiFi3 int32 accumulator safety
    if np.any(np.abs(acc) >= (1 << 31)):
        acc = np.clip(acc, -(1 << 31), (1 << 31) - 1)
    y = (acc + (1 << (rsh - 1))) >> rsh
    return _sat16(y)


def _relu_i16(x_i16: np.ndarray) -> np.ndarray:
    return np.maximum(x_i16, np.int16(0)).astype(np.int16)


def _lut_q15(x_q11: np.ndarray, lut_q15: np.ndarray) -> np.ndarray:
    x = np.clip(x_q11.astype(np.int32), -LUT_X_MAX_Q11, LUT_X_MAX_Q11)
    u = x + LUT_X_MAX_Q11
    idx = np.minimum(u >> 9, LUT_INTERVALS - 1)
    frac = u - (idx << 9)
    y0 = lut_q15[idx].astype(np.int32)
    y1 = lut_q15[idx + 1].astype(np.int32)
    y = y0 + (((y1 - y0) * frac + 256) >> 9)
    return _sat16(y)


def _gru_step_int(
    x_i16: np.ndarray,
    h_prev_q15: np.ndarray,
    ih: QuantLayerWeights,
    hh: QuantLayerWeights,
) -> np.ndarray:
    gx = _linear_int(x_i16, ih)
    gh = _linear_int(h_prev_q15, hh)
    hdim = h_prev_q15.shape[-1]
    zx, rx, nx = gx[..., :hdim], gx[..., hdim : 2 * hdim], gx[..., 2 * hdim :]
    zh, rh, nh = gh[..., :hdim], gh[..., hdim : 2 * hdim], gh[..., 2 * hdim :]

    z_q15 = _lut_q15(_sat16(zx.astype(np.int32) + zh.astype(np.int32)), SIGMOID_LUT_Q15_NP)
    r_q15 = _lut_q15(_sat16(rx.astype(np.int32) + rh.astype(np.int32)), SIGMOID_LUT_Q15_NP)

    rh_q11 = ((r_q15.astype(np.int32) * nh.astype(np.int32) + 16384) >> 15).astype(np.int32)
    n_q15 = _lut_q15(_sat16(nx.astype(np.int32) + rh_q11), TANH_LUT_Q15_NP)

    diff = h_prev_q15.astype(np.int32) - n_q15.astype(np.int32)
    h_new = n_q15.astype(np.int32) + ((z_q15.astype(np.int32) * diff + 16384) >> 15)
    return _sat16(h_new)


class PureIntResNNEmulator:
    """Bit-exact pure-integer HiFi3 inference state machine (zero floats inside NN)."""

    def __init__(self, weights: ExportedWeights) -> None:
        self.w = weights
        self.m = weights.mcfg
        self.layout = weights.layout
        self.h_sb = np.zeros((self.m.num_erb_bands, self.m.sb_hidden), dtype=np.int16)
        self.h_fb = np.zeros((self.m.fb_hidden,), dtype=np.int16)
        self.p_bar_q15: int = 0
        self.att_q15 = int(round(self.m.vad_attack_alpha * Q15_UNIT))
        self.rel_q15 = int(round(self.m.vad_release_alpha * Q15_UNIT))
        self.g_lo_q15 = int(round(self.m.echo_floor_linear * Q15_UNIT))
        self.g_hi_q15 = int(round(self.m.speech_floor_linear * Q15_UNIT))

    def reset(self) -> None:
        self.h_sb.fill(0)
        self.h_fb.fill(0)
        self.p_bar_q15 = 0

    def step_frame(self, erb_q8: np.ndarray, lf_q8: np.ndarray) -> Tuple[np.ndarray, int]:
        """Run one frame: ``erb_q8 (32, 4) int16``, ``lf_q8 (48, 3) int16`` -> ``(g_final_q15 (257,), p_speech_q15)``."""
        m = self.m
        x_erb = np.asarray(erb_q8, dtype=np.int16)
        x_lf = np.asarray(lf_q8, dtype=np.int16).reshape(-1)

        # Pathway A: 32-ERB shared subband GRU
        sb_x = _relu_i16(_linear_int(x_erb, self.w.sb_in))
        self.h_sb = _gru_step_int(sb_x, self.h_sb, self.w.sb_gru_ih, self.w.sb_gru_hh)
        sb_grp = self.h_sb.reshape(m.sb_groups, -1)
        sb_proj_parts = [
            _relu_i16(_linear_int(sb_grp[g], self.w.sb_proj_groups[g]))
            for g in range(m.sb_groups)
        ]
        sb_proj = np.concatenate(sb_proj_parts, axis=-1)  # (64,) int16 Q11

        # Pathway B: 48-bin LF harmonic encoder
        lf_e = _relu_i16(_linear_int(x_lf, self.w.lf_enc))  # (24,) int16 Q11

        # Full-band joint GRU
        fb_in = np.concatenate([sb_proj, lf_e], axis=-1)    # (88,) int16 Q11
        self.h_fb = _gru_step_int(fb_in, self.h_fb, self.w.fb_gru_ih, self.w.fb_gru_hh)

        h_fb_q11 = ((self.h_fb.astype(np.int32) + 8) >> 4).astype(np.int16)
        erb_logit = _linear_int(np.concatenate([h_fb_q11, sb_proj], axis=-1), self.w.erb_head)
        lf_logit = _linear_int(np.concatenate([h_fb_q11, lf_e], axis=-1), self.w.lf_head)
        vad_logit = _linear_int(self.h_fb, self.w.vad_head)[0]

        m_erb_q15 = _lut_q15(erb_logit, SIGMOID_LUT_Q15_NP)
        m_lf_q15 = _lut_q15(lf_logit, SIGMOID_LUT_Q15_NP)
        p_sp_q15 = int(_lut_q15(np.array([vad_logit], dtype=np.int16), SIGMOID_LUT_Q15_NP)[0])

        a_q = self.att_q15 if p_sp_q15 > self.p_bar_q15 else self.rel_q15
        self.p_bar_q15 = int((a_q * self.p_bar_q15 + (Q15_UNIT - a_q) * p_sp_q15 + 16384) >> 15)

        g_env_q15 = self.layout.interpolate_gain_q15(m_erb_q15)
        k_lf = m.num_lf_bins
        g_raw_q15 = g_env_q15.copy()
        g_raw_q15[:k_lf] = ((g_env_q15[:k_lf].astype(np.int32) * m_lf_q15.astype(np.int32) + 16384) >> 15).astype(np.int16)

        g_floor_q15 = self.g_lo_q15 + (((self.g_hi_q15 - self.g_lo_q15) * self.p_bar_q15 + 16384) >> 15)
        g_final_q15 = np.maximum(g_raw_q15, np.int16(g_floor_q15))
        g_final_q15 = np.where(self.layout.interp_active, g_final_q15, np.int16(0)).astype(np.int16)
        return g_final_q15, p_sp_q15

    def process_sequence(self, erb_q8_seq: np.ndarray, lf_q8_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run full sequence ``(T, 32, 4)``, ``(T, 48, 3)`` -> ``(g_final_q15 (T, 257), p_sp_q15 (T,))``."""
        self.reset()
        T = erb_q8_seq.shape[0]
        g_out = np.zeros((T, self.layout.interp_idx0.shape[0]), dtype=np.int16)
        p_out = np.zeros((T,), dtype=np.int16)
        for t in range(T):
            g_out[t], p_out[t] = self.step_frame(erb_q8_seq[t], lf_q8_seq[t])
        return g_out, p_out
