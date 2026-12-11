"""Dual-Path 32-ERB Subband + 48-Bin Low-Frequency Harmonic + Fullband GRU (~51K INT8 weights)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .band_layout import ErbBandLayout, build_erb_layout
from .config import AudioDSPConfig, ModelConfig
from .quant import (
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


@dataclass
class ModelOutput:
    """Outputs of Dual-Path RES-NN for training loss and waveform reconstruction."""

    g_final: torch.Tensor       # (B, T, 257) final gain in [echo_floor, 1.0] (bins 0,1,256 zeroed)
    g_raw: torch.Tensor         # (B, T, 257) raw gain before dynamic comfort floor
    m_erb: torch.Tensor         # (B, T, 32) ERB envelope mask
    m_lf: torch.Tensor          # (B, T, 48) low-frequency (<1.5 kHz) fine harmonic mask
    p_speech: torch.Tensor      # (B, T) frame speech probability in [0, 1]
    p_speech_logit: torch.Tensor  # (B, T) raw logit for BCE loss


class ResNNDualPathGru(nn.Module):
    """NDP120 HiFi3-friendly Dual-Path Subband+Fullband GRU with 48-Bin LF Harmonic Refinement.

    Exact INT8 weight budget: 51,008 bytes (~49.81 KB); all layer dims are multiples of 4.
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
        # Pathway A: 32-ERB shared subband encoder + intra-band GRU(16) + 4-group frequency projection
        self.sb_in = QuantLinear(m.sb_in_features, m.sb_hidden, in_q=m.input_q, out_q=m.act_q)
        self.sb_gru = QuantGRUCell(m.sb_hidden, m.sb_hidden, in_q=m.act_q, act_q=m.act_q)
        bands_per_grp = m.num_erb_bands // m.sb_groups
        self.sb_proj_groups = nn.ModuleList(
            [
                QuantLinear(bands_per_grp * m.sb_hidden, m.sb_proj_per_group, in_q=m.state_q, out_q=m.act_q)
                for _ in range(m.sb_groups)
            ]
        )

        # Pathway B: 48-bin (<1.5 kHz) fine harmonic encoder
        self.lf_enc = QuantLinear(m.num_lf_bins * m.lf_in_features, m.lf_hidden, in_q=m.input_q, out_q=m.act_q)

        # Full-band joint temporal core
        self.fb_gru = QuantGRUCell(m.fb_in_dim, m.fb_hidden, in_q=m.act_q, act_q=m.act_q)

        # Dual mask heads + padded VAD/speech head
        self.erb_head = QuantLinear(m.erb_head_in_dim, m.num_erb_bands, in_q=m.act_q, out_q=m.act_q)
        self.lf_head = QuantLinear(m.lf_head_in_dim, m.num_lf_bins, in_q=m.act_q, out_q=m.act_q)
        self.vad_head = QuantLinear(m.fb_hidden, m.vad_head_out, in_q=m.state_q, out_q=m.act_q)

        self.register_buffer("sigmoid_lut", torch.from_numpy(SIGMOID_LUT_Q15_NP.astype(np.int32)))
        self.register_buffer("interp_idx0", torch.from_numpy(self.layout.interp_idx0.astype(np.int64)))
        self.register_buffer("interp_w0_q15", torch.from_numpy(self.layout.interp_w0_q15.astype(np.int32)))
        self.register_buffer("interp_active", torch.from_numpy(self.layout.interp_active.astype(np.bool_)))
        self.register_buffer("interp_mat_f32", torch.from_numpy(self.layout.interp_mat_f32.astype(np.float32)))

        self.qat_enabled: bool = False

    def set_qat(self, enabled: bool, freeze_scales: bool = False) -> None:
        self.qat_enabled = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, QuantLinear):
                mod.qat_enabled = bool(enabled)
                mod.scale_frozen = bool(freeze_scales)
                if enabled:
                    mod.refresh_w_q()
            elif isinstance(mod, QuantGRUCell):
                mod.qat_enabled = bool(enabled)

    def count_int8_weight_bytes(self) -> Dict[str, int]:
        """Count exact INT8 weight bytes and INT16 bias bytes for every QuantLinear layer."""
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

    def _interpolate_erb(self, m_erb: torch.Tensor) -> torch.Tensor:
        """Interpolate (B, T, 32) -> (B, T, 257) matching exact integer Q15 synthesis."""
        if not self.qat_enabled:
            return torch.matmul(m_erb, self.interp_mat_f32.t())

        with torch.no_grad():
            g_q15 = torch.clamp(torch.round(m_erb * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
            idx0 = self.interp_idx0
            idx1 = torch.clamp(idx0 + 1, max=self.mcfg.num_erb_bands - 1)
            w0 = self.interp_w0_q15.to(torch.int64)
            w1 = torch.where(self.interp_active, Q15_ONE - w0, torch.zeros_like(w0))
            g0 = g_q15[..., idx0]
            g1 = g_q15[..., idx1]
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
        """Forward pass over ``erb_q8 (B, T, 32, 4)`` and ``lf_q8 (B, T, 48, 3)`` (int16 Q8 as float32)."""
        bsz, seq_len, n_erb, _ = erb_q8.shape
        m = self.mcfg
        device = erb_q8.device
        dtype = erb_q8.dtype

        x_erb = erb_q8 / float(1 << m.input_q)
        x_lf = lf_q8.reshape(bsz, seq_len, -1) / float(1 << m.input_q)

        if states is None:
            h_sb = torch.zeros(bsz, n_erb, m.sb_hidden, device=device, dtype=dtype)
            h_fb = torch.zeros(bsz, m.fb_hidden, device=device, dtype=dtype)
            p_bar = torch.zeros(bsz, device=device, dtype=dtype)
        else:
            h_sb, h_fb, p_bar = states

        m_erb_list = []
        m_lf_list = []
        p_sp_list = []
        p_logit_list = []
        p_bar_list = []

        att_q15 = int(round(m.vad_attack_alpha * Q15_UNIT))
        rel_q15 = int(round(m.vad_release_alpha * Q15_UNIT))

        for t in range(seq_len):
            # Pathway A: shared subband encoder + GRU across 32 ERB bands
            sb_x = F.relu(self.sb_in(x_erb[:, t]))  # (B, 32, 16) Q11
            h_sb = self.sb_gru(sb_x, h_sb)          # (B, 32, 16) Q15
            sb_grp = h_sb.reshape(bsz, m.sb_groups, -1)
            sb_proj_parts = [F.relu(grp_lin(sb_grp[:, g])) for g, grp_lin in enumerate(self.sb_proj_groups)]
            sb_proj = torch.cat(sb_proj_parts, dim=-1)  # (B, 64) Q11

            # Pathway B: 48-bin LF harmonic encoder
            lf_e = F.relu(self.lf_enc(x_lf[:, t]))      # (B, 24) Q11

            # Joint full-band GRU
            fb_in = torch.cat([sb_proj, lf_e], dim=-1)  # (B, 88) Q11
            h_fb = self.fb_gru(fb_in, h_fb)             # (B, 64) Q15

            # Quantize h_fb Q15 -> Q11 before skip-concat with Q11 projections
            if self.qat_enabled:
                h_fb_q11 = _ste_floor((_ste_round(h_fb * float(Q15_UNIT)) + 8.0) / 16.0) / 2048.0
            else:
                h_fb_q11 = h_fb

            erb_logit = self.erb_head(torch.cat([h_fb_q11, sb_proj], dim=-1))  # (B, 32) Q11
            lf_logit = self.lf_head(torch.cat([h_fb_q11, lf_e], dim=-1))       # (B, 48) Q11
            vad_logit_all = self.vad_head(h_fb)                                # (B, 4) Q11
            vad_logit = vad_logit_all[:, 0]

            m_erb_t = lut_activation_q15(erb_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)
            m_lf_t = lut_activation_q15(lf_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)
            p_sp_t = lut_activation_q15(vad_logit, self.sigmoid_lut, "sigmoid", self.qat_enabled)

            if not self.qat_enabled:
                alpha = torch.where(p_sp_t > p_bar, torch.full_like(p_bar, m.vad_attack_alpha), torch.full_like(p_bar, m.vad_release_alpha))
                p_bar = alpha * p_bar + (1.0 - alpha) * p_sp_t
            else:
                with torch.no_grad():
                    ps_q = torch.clamp(torch.round(p_sp_t * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                    pb_q = torch.clamp(torch.round(p_bar * float(Q15_UNIT)), 0, Q15_ONE).to(torch.int64)
                    a_q = torch.where(ps_q > pb_q, torch.full_like(pb_q, att_q15), torch.full_like(pb_q, rel_q15))
                    pb_new = (a_q * pb_q + (Q15_UNIT - a_q) * ps_q + 16384) >> 15
                    p_bar_q = pb_new.to(dtype) / float(Q15_UNIT)
                alpha = torch.where(p_sp_t > p_bar, torch.full_like(p_bar, m.vad_attack_alpha), torch.full_like(p_bar, m.vad_release_alpha))
                p_bar_s = alpha * p_bar + (1.0 - alpha) * p_sp_t
                p_bar = p_bar_s + (p_bar_q - p_bar_s).detach()

            m_erb_list.append(m_erb_t)
            m_lf_list.append(m_lf_t)
            p_sp_list.append(p_sp_t)
            p_logit_list.append(vad_logit)
            p_bar_list.append(p_bar)

        m_erb = torch.stack(m_erb_list, dim=1)          # (B, T, 32)
        m_lf = torch.stack(m_lf_list, dim=1)            # (B, T, 48)
        p_speech = torch.stack(p_sp_list, dim=1)        # (B, T)
        p_logit = torch.stack(p_logit_list, dim=1)      # (B, T)
        p_bar_seq = torch.stack(p_bar_list, dim=1)      # (B, T)

        g_env = self._interpolate_erb(m_erb)            # (B, T, 257)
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

        # Speech-aware dynamic comfort floor: -35 dB (pure echo/silence) -> -22 dB (near speech)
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
            p_speech_logit=p_logit,
        )
        return out, (h_sb, h_fb, p_bar)
