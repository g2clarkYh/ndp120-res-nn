"""Vectorized Dual-Path 32-ERB Subband + 48-Bin LF Harmonic + Fullband GRU."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .band_layout import ErbBandLayout, build_erb_layout
from .config import AudioDSPConfig, ModelConfig
from .qat_kernels import fast_gru_scan_qat
from .quant import (
    INT8_SYM_MAX,
    INT16_MAX,
    INT16_MIN,
    LUT_HALF_STEP,
    LUT_INTERVALS,
    LUT_STEP_SHIFT,
    LUT_X_MAX_Q11,
    Q11_SCALE,
    Q15_ONE,
    Q15_UNIT,
    SIGMOID_LUT_Q15_NP,
    QuantGRUCell,
    QuantLinear,
    _ste_clamp,
    _ste_floor,
    _ste_round,
    lut_activation_q15,
)

Q15_HALF_UNIT = float(Q15_UNIT // 2)  # 16384.0: half-LSB rounding bias for Q15 right-shift
Q15_SCALE_F = float(Q15_UNIT)         # 32768.0
Q15_TO_Q11_HALF = 8.0                 # 2^4 / 2: nearest rounding bias for Q15 -> Q11 (>> 4)
Q15_TO_Q11_DIV = 16.0                 # 2^4
LUT_STEP_Q11 = 1 << LUT_STEP_SHIFT    # 512 Q11 units per LUT interval

_COMPILED_QAT_GATE_FN: Optional[Callable[..., torch.Tensor]] = None
_COMPILED_QAT_GATE_FAILED: bool = False
_DISABLE_SINGLE_STEP_COMPILE: bool = False


def _gru_scan_fp32(
    gx_seq: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
    h0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 GRU recurrence over time (T, N, 3*H) -> (T, N, H), (N, H)."""
    h = h0
    hs: List[torch.Tensor] = []
    for t in range(gx_seq.shape[0]):
        gh = F.linear(h, w_hh, b_hh)
        zx, rx, nx = gx_seq[t].chunk(3, dim=-1)
        zh, rh, nh = gh.chunk(3, dim=-1)
        z = torch.sigmoid(zx + zh)
        r = torch.sigmoid(rx + rh)
        n = torch.tanh(nx + r * nh)
        h = n + z * (h - n)
        hs.append(h)
    return torch.stack(hs, dim=0), h


def _lut_q15_from_q11(x_q11_f: torch.Tensor, lut_q15: torch.Tensor, is_sigmoid: bool) -> torch.Tensor:
    """Fast LUT taking integer-scaled Q11 float tensor -> integer-scaled Q15 float tensor with STE."""
    x_scaled = x_q11_f / Q11_SCALE
    smooth_q15 = (torch.sigmoid(x_scaled) if is_sigmoid else torch.tanh(x_scaled)) * Q15_SCALE_F
    x_q11 = torch.clamp(torch.round(x_q11_f.detach()), -LUT_X_MAX_Q11, LUT_X_MAX_Q11).to(torch.int64)
    u = x_q11 + LUT_X_MAX_Q11
    idx = torch.clamp(u >> LUT_STEP_SHIFT, 0, LUT_INTERVALS - 1)
    frac = u - (idx << LUT_STEP_SHIFT)
    idx_flat = idx.reshape(-1)
    y0 = lut_q15.gather(0, idx_flat).view_as(idx).to(torch.int64)
    y1 = lut_q15.gather(0, idx_flat + 1).view_as(idx).to(torch.int64)
    y_q15 = (y0 + (((y1 - y0) * frac + LUT_HALF_STEP) >> LUT_STEP_SHIFT)).to(x_q11_f.dtype)
    return smooth_q15 + (y_q15 - smooth_q15).detach()


def _gru_qat_gate_train(
    gx_t: torch.Tensor,
    gh_int: torch.Tensor,
    h_int: torch.Tensor,
    luts: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Single-step QAT GRU gate + LUT update in fast float32 STE (safe for single-step torch.compile)."""
    sig_lut, tanh_lut = luts
    hdim = h_int.shape[-1]
    zr_pre = _ste_clamp(gx_t[:, : 2 * hdim] + gh_int[:, : 2 * hdim], INT16_MIN, INT16_MAX)
    z_q15, r_q15 = _lut_q15_from_q11(zr_pre, sig_lut, True).chunk(2, dim=-1)

    rh_q11 = _ste_floor((r_q15 * gh_int[:, 2 * hdim :] + Q15_HALF_UNIT) / Q15_SCALE_F)
    n_pre = _ste_clamp(gx_t[:, 2 * hdim :] + rh_q11, INT16_MIN, INT16_MAX)
    n_q15 = _lut_q15_from_q11(n_pre, tanh_lut, False)
    delta = _ste_floor((z_q15 * (h_int - n_q15) + Q15_HALF_UNIT) / Q15_SCALE_F)
    return _ste_clamp(n_q15 + delta, INT16_MIN, INT16_MAX)


def _gru_qat_gate_eval(
    gx_t: torch.Tensor,
    gh_int: torch.Tensor,
    h_int: torch.Tensor,
    luts: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Single-step QAT GRU gate + LUT update with exact int64 arithmetic for 0-2 LSB HiFi3 parity."""
    sig_lut, tanh_lut = luts
    hdim = h_int.shape[-1]
    zr_pre = _ste_clamp(gx_t[:, : 2 * hdim] + gh_int[:, : 2 * hdim], INT16_MIN, INT16_MAX)
    z_q15, r_q15 = _lut_q15_from_q11(zr_pre, sig_lut, True).chunk(2, dim=-1)

    nh_q11 = gh_int[:, 2 * hdim :]
    rh_smooth = (r_q15 * nh_q11 + Q15_HALF_UNIT) / Q15_SCALE_F
    rh_exact = ((r_q15.detach().to(torch.int64) * nh_q11.detach().to(torch.int64) + (Q15_UNIT // 2)) >> 15).to(h_int.dtype)
    rh_q11 = rh_smooth + (rh_exact - rh_smooth).detach()

    n_pre = _ste_clamp(gx_t[:, 2 * hdim :] + rh_q11, INT16_MIN, INT16_MAX)
    n_q15 = _lut_q15_from_q11(n_pre, tanh_lut, False)

    hn_smooth = torch.clamp(n_q15 + (z_q15 * (h_int - n_q15) + Q15_HALF_UNIT) / Q15_SCALE_F, INT16_MIN, INT16_MAX)
    n_i64 = n_q15.detach().to(torch.int64)
    z_i64 = z_q15.detach().to(torch.int64)
    h_i64 = h_int.detach().to(torch.int64)
    hn_exact = torch.clamp(n_i64 + ((z_i64 * (h_i64 - n_i64) + (Q15_UNIT // 2)) >> 15), -32768, 32767).to(h_int.dtype)
    return hn_smooth + (hn_exact - hn_smooth).detach()


def _run_qat_gate_step(
    gx_t: torch.Tensor,
    gh_int: torch.Tensor,
    h_int: torch.Tensor,
    luts: Tuple[torch.Tensor, torch.Tensor],
    exact_int: bool,
) -> torch.Tensor:
    global _COMPILED_QAT_GATE_FN, _COMPILED_QAT_GATE_FAILED
    if exact_int:
        return _gru_qat_gate_eval(gx_t, gh_int, h_int, luts)
    if (
        h_int.is_cuda
        and not _DISABLE_SINGLE_STEP_COMPILE
        and not _COMPILED_QAT_GATE_FAILED
        and hasattr(torch, "compile")
        and not torch.cuda.is_current_stream_capturing()
    ):
        try:
            if _COMPILED_QAT_GATE_FN is None:
                _COMPILED_QAT_GATE_FN = torch.compile(_gru_qat_gate_train, fullgraph=False)
            return _COMPILED_QAT_GATE_FN(gx_t, gh_int, h_int, luts)
        except Exception:
            _COMPILED_QAT_GATE_FAILED = True
            _COMPILED_QAT_GATE_FN = None
    return _gru_qat_gate_train(gx_t, gh_int, h_int, luts)


def _project_hh_qat(
    h_int: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    scale_pair: Tuple[torch.Tensor, torch.Tensor],
    exact_int: bool,
) -> torch.Tensor:
    shift_div, half = scale_pair
    dot_h = F.linear(h_int, w_hh_int, None)
    if not exact_int:
        return _ste_clamp(_ste_floor((dot_h + half) / shift_div) + b_hh_int, INT16_MIN, INT16_MAX)
    gh_smooth = torch.clamp((dot_h + half) / shift_div + b_hh_int, INT16_MIN, INT16_MAX)
    with torch.no_grad():
        shift_d = shift_div.to(torch.float64)
        half_d = 0.5 * shift_d
        dot_exact = F.linear(h_int.detach().double(), w_hh_int.detach().double(), None)
        dot_exact.add_(half_d).div_(shift_d).floor_().add_(b_hh_int.detach().double()).clamp_(INT16_MIN, INT16_MAX)
        gh_exact = dot_exact.to(h_int.dtype)
    return gh_smooth + (gh_exact - gh_smooth).detach()


def _gru_scan_qat(
    gx_seq: torch.Tensor,
    hh_params: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    h0: torch.Tensor,
    luts: Tuple[torch.Tensor, torch.Tensor],
    exact_int: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """HiFi3-bit-exact QAT GRU recurrence in native Q11/Q15 integer-scaled units (zero .item() sync)."""
    w_hh_int, b_hh_int, shift_div, half = hh_params
    scale_pair = (shift_div, half)
    gx_q11_seq = _ste_round(gx_seq * Q11_SCALE)
    h_int = _ste_clamp(_ste_round(h0 * Q15_SCALE_F), INT16_MIN, INT16_MAX)
    hs: List[torch.Tensor] = []
    for t in range(gx_seq.shape[0]):
        gh_int = _project_hh_qat(h_int, w_hh_int, b_hh_int, scale_pair, exact_int)
        h_int = _run_qat_gate_step(gx_q11_seq[t], gh_int, h_int, luts, exact_int)
        hs.append(h_int)
    return torch.stack(hs, dim=0) / Q15_SCALE_F, h_int / Q15_SCALE_F


def _smooth_p_bar_fp32(
    p_sp: torch.Tensor,
    p_bar0: torch.Tensor,
    att: float,
    rel: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    att_t = p_sp.new_full((), att)
    rel_t = p_sp.new_full((), rel)
    p_bar = p_bar0
    outs: List[torch.Tensor] = []
    for t in range(p_sp.shape[1]):
        ps = p_sp[:, t]
        alpha = torch.where(ps > p_bar, att_t, rel_t)
        p_bar = alpha * p_bar + (1.0 - alpha) * ps
        outs.append(p_bar)
    return torch.stack(outs, dim=1), p_bar


def _smooth_p_bar_qat(
    p_sp: torch.Tensor,
    p_bar0: torch.Tensor,
    att: float,
    rel: float,
    att_q15: int,
    rel_q15: int,
    exact_int: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    att_t = p_sp.new_full((), att)
    rel_t = p_sp.new_full((), rel)
    p_bar = p_bar0
    outs: List[torch.Tensor] = []

    if not exact_int:
        att_f = float(att_q15)
        rel_f = float(rel_q15)
        for t in range(p_sp.shape[1]):
            ps = p_sp[:, t]
            ps_q = torch.clamp(torch.round(ps.detach() * Q15_SCALE_F), 0.0, float(Q15_ONE))
            pb_q = torch.clamp(torch.round(p_bar.detach() * Q15_SCALE_F), 0.0, float(Q15_ONE))
            a_f = torch.where(ps_q > pb_q, att_f, rel_f)
            pb_new = torch.floor((a_f * pb_q + (Q15_SCALE_F - a_f) * ps_q + Q15_HALF_UNIT) * (1.0 / Q15_SCALE_F))
            p_bar_q = pb_new * (1.0 / Q15_SCALE_F)

            alpha = torch.where(ps > p_bar, att_t, rel_t)
            p_bar_s = alpha * p_bar + (1.0 - alpha) * ps
            p_bar = p_bar_s + (p_bar_q - p_bar_s).detach()
            outs.append(p_bar)
        return torch.stack(outs, dim=1), p_bar

    att_q = p_sp.new_full((), att_q15, dtype=torch.int64)
    rel_q = p_sp.new_full((), rel_q15, dtype=torch.int64)
    for t in range(p_sp.shape[1]):
        ps = p_sp[:, t]
        ps_q = torch.clamp(torch.round(ps.detach() * Q15_SCALE_F), 0.0, float(Q15_ONE)).to(torch.int64)
        pb_q = torch.clamp(torch.round(p_bar.detach() * Q15_SCALE_F), 0.0, float(Q15_ONE)).to(torch.int64)
        a_q = torch.where(ps_q > pb_q, att_q, rel_q)
        pb_new = (a_q * pb_q + (Q15_UNIT - a_q) * ps_q + (Q15_UNIT // 2)) >> 15
        p_bar_q = pb_new.to(p_sp.dtype) / Q15_SCALE_F

        alpha = torch.where(ps > p_bar, att_t, rel_t)
        p_bar_s = alpha * p_bar + (1.0 - alpha) * ps
        p_bar = p_bar_s + (p_bar_q - p_bar_s).detach()
        outs.append(p_bar)
    return torch.stack(outs, dim=1), p_bar


@dataclass
class ModelOutput:
    """Outputs of Dual-Path RES-NN for training loss and waveform reconstruction."""

    g_final: torch.Tensor         # (B, T, 257) final gain in [echo_floor, 1.0] (bins 0,1,256 zeroed)
    g_raw: torch.Tensor           # (B, T, 257) raw gain before dynamic comfort floor
    m_erb: torch.Tensor           # (B, T, 32) ERB envelope mask
    m_lf: torch.Tensor            # (B, T, 48) low-frequency (<1.5 kHz) fine harmonic mask
    p_speech: torch.Tensor        # (B, T) frame speech probability in [0, 1]
    p_speech_logit: torch.Tensor  # (B, T) raw logit for BCE loss


class ResNNDualPathGru(nn.Module):
    """NDP120 HiFi3-friendly Dual-Path Subband+Fullband GRU with 48-Bin LF Harmonic Refinement.

    Exact INT8 weight budget: 51,008 bytes (~49.81 KB); all layer dims are multiples of 4.
    All non-recurrent layers execute as batched (B*T, ...) GEMMs; GRU recurrences run in C++ TorchScript.
    """

    def __init__(
        self,
        model_cfg: Optional[ModelConfig] = None,
        dsp_cfg: Optional[AudioDSPConfig] = None,
        layout: Optional[ErbBandLayout] = None,
    ) -> None:
        super().__init__()
        self.mcfg = ModelConfig() if model_cfg is None else model_cfg
        self.dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
        self.layout = build_erb_layout(self.dcfg.sample_rate, self.dcfg.fft_size) if layout is None else layout

        m = self.mcfg
        self.sb_in = QuantLinear(m.sb_in_features, m.sb_hidden, in_q=m.input_q, out_q=m.act_q)
        self.sb_gru = QuantGRUCell(m.sb_hidden, m.sb_hidden, in_q=m.act_q, act_q=m.act_q)
        bands_per_grp = m.num_erb_bands // m.sb_groups
        self.sb_proj_groups = nn.ModuleList(
            [
                QuantLinear(bands_per_grp * m.sb_hidden, m.sb_proj_per_group, in_q=m.state_q, out_q=m.act_q)
                for _ in range(m.sb_groups)
            ]
        )

        self.lf_enc = QuantLinear(m.num_lf_bins * m.lf_in_features, m.lf_hidden, in_q=m.input_q, out_q=m.act_q)
        self.fb_gru = QuantGRUCell(m.fb_in_dim, m.fb_hidden, in_q=m.act_q, act_q=m.act_q)

        self.erb_head = QuantLinear(m.erb_head_in_dim, m.num_erb_bands, in_q=m.act_q, out_q=m.act_q)
        self.lf_head = QuantLinear(m.lf_head_in_dim, m.num_lf_bins, in_q=m.act_q, out_q=m.act_q)
        self.vad_head = QuantLinear(m.fb_hidden, m.vad_head_out, in_q=m.state_q, out_q=m.act_q)

        self.register_buffer("sigmoid_lut", torch.from_numpy(SIGMOID_LUT_Q15_NP.astype(np.int32)))
        self.register_buffer("interp_idx0", torch.from_numpy(self.layout.interp_idx0.astype(np.int64)))
        self.register_buffer("interp_w0_q15", torch.from_numpy(self.layout.interp_w0_q15.astype(np.int32)))
        self.register_buffer("interp_active", torch.from_numpy(self.layout.interp_active.astype(np.bool_)))
        self.register_buffer("interp_mat_f32", torch.from_numpy(self.layout.interp_mat_f32.astype(np.float32)))

        self.qat_enabled: bool = False
        self.qat_exact_int: bool = True

    def set_qat(self, enabled: bool, freeze_scales: bool = False, exact_int: bool = True) -> None:
        self.qat_enabled = bool(enabled)
        self.qat_exact_int = bool(exact_int)
        for mod in self.modules():
            if isinstance(mod, QuantLinear):
                mod.qat_enabled = bool(enabled)
                mod.scale_frozen = bool(freeze_scales)
                mod.exact_int = bool(exact_int)
                if enabled and not freeze_scales:
                    mod.refresh_w_q()
            elif isinstance(mod, QuantGRUCell):
                mod.qat_enabled = bool(enabled)

    def count_int8_weight_bytes(self) -> Dict[str, int]:
        w_bytes = 0
        b_bytes = 0
        per_layer: Dict[str, int] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, QuantLinear):
                wb = int(mod.weight.numel())
                bb = int(mod.bias.numel()) * 2
                w_bytes += wb
                b_bytes += bb
                per_layer[name] = wb
        per_layer["total_weight_bytes"] = w_bytes
        per_layer["total_bias_bytes"] = b_bytes
        per_layer["total_rodata_bytes"] = w_bytes + b_bytes
        return per_layer

    def count_macs_per_frame(self) -> int:
        m = self.mcfg
        macs = 0
        macs += m.num_erb_bands * (self.sb_in.in_features * self.sb_in.out_features)
        macs += m.num_erb_bands * (
            self.sb_gru.ih.in_features * self.sb_gru.ih.out_features
            + self.sb_gru.hh.in_features * self.sb_gru.hh.out_features
        )
        for g in self.sb_proj_groups:
            macs += g.in_features * g.out_features
        macs += self.lf_enc.in_features * self.lf_enc.out_features
        macs += (
            self.fb_gru.ih.in_features * self.fb_gru.ih.out_features
            + self.fb_gru.hh.in_features * self.fb_gru.hh.out_features
        )
        macs += self.erb_head.in_features * self.erb_head.out_features
        macs += self.lf_head.in_features * self.lf_head.out_features
        macs += self.vad_head.in_features * self.vad_head.out_features
        return int(macs)

    def _run_gru_sequence(
        self,
        cell: QuantGRUCell,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run ``cell`` over ``x_seq (T, N, in_dim)``: cuDNN fused GRU in FP32, single-step compiled in QAT."""
        if not self.qat_enabled:
            hdim = cell.hidden_size
            # QuantGRUCell stores gates as (z, r, n); PyTorch/cuDNN _VF.gru expects (r, z, n)
            w_ih = torch.cat(
                [cell.ih.weight[hdim : 2 * hdim], cell.ih.weight[:hdim], cell.ih.weight[2 * hdim :]], dim=0
            ).contiguous()
            w_hh = torch.cat(
                [cell.hh.weight[hdim : 2 * hdim], cell.hh.weight[:hdim], cell.hh.weight[2 * hdim :]], dim=0
            ).contiguous()
            b_ih = torch.cat(
                [cell.ih.bias[hdim : 2 * hdim], cell.ih.bias[:hdim], cell.ih.bias[2 * hdim :]], dim=0
            ).contiguous()
            b_hh = torch.cat(
                [cell.hh.bias[hdim : 2 * hdim], cell.hh.bias[:hdim], cell.hh.bias[2 * hdim :]], dim=0
            ).contiguous()
            out_seq, h_last = torch._VF.gru(
                x_seq.contiguous(),
                h0.unsqueeze(0).contiguous(),
                [w_ih, w_hh, b_ih, b_hh],
                True,
                1,
                0.0,
                self.training,
                False,
                False,
            )
            return out_seq, h_last.squeeze(0)

        gx_seq = cell.ih(x_seq)  # single batched GEMM across all T frames
        if cell.hh.training and not cell.hh.scale_frozen:
            cell.hh.refresh_w_q()
        wq_t, rshift_t = cell.hh._effective_q_tensors()
        w_scale = torch.exp2(wq_t.to(x_seq.dtype))
        out_scale = float(1 << cell.hh.out_q)
        w_int = _ste_clamp(_ste_round(cell.hh.weight * w_scale), -INT8_SYM_MAX, INT8_SYM_MAX)
        b_int = _ste_clamp(_ste_round(cell.hh.bias * out_scale), INT16_MIN, INT16_MAX)
        shift_div = torch.exp2(rshift_t.to(x_seq.dtype))
        if not self.training and self.qat_exact_int:
            half = 0.5 * shift_div
            return _gru_scan_qat(
                gx_seq,
                (w_int, b_int, shift_div, half),
                h0,
                (cell.sigmoid_lut, cell.tanh_lut),
                True,
            )
        gx_q11_seq = _ste_round(gx_seq * Q11_SCALE)
        h0_int = _ste_clamp(_ste_round(h0 * Q15_SCALE_F), INT16_MIN, INT16_MAX)
        return fast_gru_scan_qat(gx_q11_seq, w_int, b_int, shift_div, h0_int)

    def _interpolate_erb(self, m_erb: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return torch.matmul(m_erb, self.interp_mat_f32.t())

        with torch.no_grad():
            g_q15 = torch.clamp(torch.round(m_erb * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
            idx0 = self.interp_idx0
            idx1 = torch.clamp(idx0 + 1, max=self.mcfg.num_erb_bands - 1)
            w0 = self.interp_w0_q15.to(torch.int64)
            w1 = torch.where(self.interp_active, Q15_ONE - w0, torch.zeros_like(w0))
            g0 = g_q15.index_select(-1, idx0)
            g1 = g_q15.index_select(-1, idx1)
            out_q15 = (g0 * w0 + g1 * w1 + 16384) >> 15
            out_q15 = torch.where(self.interp_active, out_q15, torch.zeros_like(out_q15))
            out_f = out_q15.to(m_erb.dtype) / float(Q15_UNIT)
        smooth = torch.matmul(m_erb, self.interp_mat_f32.t())
        return smooth + (out_f - smooth).detach()

    def forward(
        self,
        erb_q8: torch.Tensor,
        lf_q8: torch.Tensor,
        states: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[ModelOutput, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Vectorized forward pass over ``erb_q8 (B, T, 32, 4)`` and ``lf_q8 (B, T, 48, 3)``."""
        bsz, seq_len, n_erb, _ = erb_q8.shape
        m = self.mcfg
        device = erb_q8.device
        dtype = erb_q8.dtype

        x_erb = erb_q8 / float(1 << m.input_q)
        x_lf = lf_q8.reshape(bsz, seq_len, -1) / float(1 << m.input_q)

        if states is None:
            h_sb0 = torch.zeros(bsz, n_erb, m.sb_hidden, device=device, dtype=dtype)
            h_fb0 = torch.zeros(bsz, m.fb_hidden, device=device, dtype=dtype)
            p_bar0 = torch.zeros(bsz, device=device, dtype=dtype)
        else:
            h_sb0, h_fb0, p_bar0 = states

        # 1. Pathway A: Batched sb_in across all (B, T, 32) + TorchScript sb_gru recurrence
        sb_x = F.relu(self.sb_in(x_erb))  # (B, T, 32, 16)
        sb_x_tn = sb_x.permute(1, 0, 2, 3).reshape(seq_len, bsz * n_erb, m.sb_hidden)
        h_sb_tn, h_sb_last_flat = self._run_gru_sequence(
            self.sb_gru, sb_x_tn, h_sb0.reshape(bsz * n_erb, m.sb_hidden)
        )
        h_sb_seq = h_sb_tn.reshape(seq_len, bsz, n_erb, m.sb_hidden).permute(1, 0, 2, 3)  # (B, T, 32, 16)
        h_sb_last = h_sb_last_flat.reshape(bsz, n_erb, m.sb_hidden)

        # Batched 4-group frequency projection across all (B, T) at once
        sb_grp = h_sb_seq.reshape(bsz, seq_len, m.sb_groups, -1)
        sb_proj = torch.cat(
            [F.relu(grp_lin(sb_grp[:, :, g])) for g, grp_lin in enumerate(self.sb_proj_groups)],
            dim=-1,
        )  # (B, T, 64)

        # 2. Pathway B: Batched 48-bin LF harmonic encoder across all (B, T) at once
        lf_e = F.relu(self.lf_enc(x_lf))  # (B, T, 24)

        # 3. Full-band joint GRU (batched ih + TorchScript hh recurrence)
        fb_in = torch.cat([sb_proj, lf_e], dim=-1)  # (B, T, 88)
        h_fb_tb, h_fb_last = self._run_gru_sequence(self.fb_gru, fb_in.transpose(0, 1), h_fb0)
        h_fb_seq = h_fb_tb.transpose(0, 1)  # (B, T, 64)

        # 4. Batched output heads across all (B, T) at once
        if self.qat_enabled:
            h_fb_q11 = _ste_floor((_ste_round(h_fb_seq * Q15_SCALE_F) + Q15_TO_Q11_HALF) / Q15_TO_Q11_DIV) / Q11_SCALE
        else:
            h_fb_q11 = h_fb_seq

        erb_logit = self.erb_head(torch.cat([h_fb_q11, sb_proj], dim=-1))  # (B, T, 32)
        lf_logit = self.lf_head(torch.cat([h_fb_q11, lf_e], dim=-1))       # (B, T, 48)
        vad_logit = self.vad_head(h_fb_seq)[:, :, 0]                       # (B, T)

        m_erb = lut_activation_q15(erb_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)
        m_lf = lut_activation_q15(lf_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)
        p_speech = lut_activation_q15(vad_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)

        # 5. Fast TorchScript p_bar smoother
        if not self.qat_enabled:
            p_bar_seq, p_bar_last = _smooth_p_bar_fp32(p_speech, p_bar0, m.vad_attack_alpha, m.vad_release_alpha)
        else:
            att_q15 = int(round(m.vad_attack_alpha * Q15_UNIT))
            rel_q15 = int(round(m.vad_release_alpha * Q15_UNIT))
            p_bar_seq, p_bar_last = _smooth_p_bar_qat(
                p_speech,
                p_bar0,
                m.vad_attack_alpha,
                m.vad_release_alpha,
                att_q15,
                rel_q15,
                exact_int=(not self.training and self.qat_exact_int),
            )

        # 6. ERB interpolation + LF harmonic refinement + speech-aware dynamic floor
        g_env = self._interpolate_erb(m_erb)
        k_lf = m.num_lf_bins
        if not self.qat_enabled:
            g_lf = g_env[:, :, :k_lf] * m_lf
        else:
            g_lf_s = g_env[:, :, :k_lf] * m_lf
            with torch.no_grad():
                ge_q = torch.clamp(torch.round(g_env[:, :, :k_lf] * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                ml_q = torch.clamp(torch.round(m_lf * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                gl_q = (ge_q * ml_q + 16384) >> 15
                g_lf_q = gl_q.to(dtype) / float(Q15_UNIT)
            g_lf = g_lf_s + (g_lf_q - g_lf_s).detach()

        g_raw = torch.cat([g_lf, g_env[:, :, k_lf:]], dim=-1)
        g_raw = torch.where(self.interp_active[None, None, :], g_raw, torch.zeros_like(g_raw))

        g_lo_q = int(round(m.echo_floor_linear * Q15_UNIT))
        g_hi_q = int(round(m.speech_floor_linear * Q15_UNIT))
        if not self.qat_enabled:
            g_floor = m.echo_floor_linear + p_bar_seq * (m.speech_floor_linear - m.echo_floor_linear)
            g_final = torch.maximum(g_raw, g_floor.unsqueeze(-1))
        else:
            g_floor_s = m.echo_floor_linear + p_bar_seq * (m.speech_floor_linear - m.echo_floor_linear)
            g_final_s = torch.maximum(g_raw, g_floor_s.unsqueeze(-1))
            with torch.no_grad():
                pb_q = torch.clamp(torch.round(p_bar_seq * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                gf_q = g_lo_q + (((g_hi_q - g_lo_q) * pb_q + 16384) >> 15)
                gr_q = torch.clamp(torch.round(g_raw * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                gt_q = torch.maximum(gr_q, gf_q.unsqueeze(-1))
                g_final_q = gt_q.to(dtype) / float(Q15_UNIT)
            g_final = g_final_s + (g_final_q - g_final_s).detach()

        g_final = torch.where(self.interp_active[None, None, :], g_final, torch.zeros_like(g_final))

        out = ModelOutput(
            g_final=g_final,
            g_raw=g_raw,
            m_erb=m_erb,
            m_lf=m_lf,
            p_speech=p_speech,
            p_speech_logit=vad_logit,
        )
        return out, (h_sb_last, h_fb_last, p_bar_last)
