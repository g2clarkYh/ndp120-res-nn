"""HiFi3-bit-exact INT8/INT16 Quantization-Aware Training (QAT) primitives and Q15 LUTs."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LUT_INTERVALS = 64
LUT_SIZE = LUT_INTERVALS + 1  # 65 points covering [-8.0, +8.0] in Q11 (step = 0.25 = 512)
LUT_X_MAX_Q11 = 16384         # 8.0 * 2048
Q15_ONE = 32767
Q15_UNIT = 32768


def build_sigmoid_tanh_luts_q15() -> Tuple[np.ndarray, np.ndarray]:
    """Build 65-entry Q15 LUTs for sigmoid and tanh over [-8.0, +8.0] (step 0.25)."""
    xs = np.linspace(-8.0, 8.0, LUT_SIZE, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-xs))
    th = np.tanh(xs)
    sig_q15 = np.clip(np.round(sig * Q15_ONE), 0, Q15_ONE).astype(np.int16)
    tanh_q15 = np.clip(np.round(th * Q15_ONE), -Q15_ONE, Q15_ONE).astype(np.int16)
    return sig_q15, tanh_q15


SIGMOID_LUT_Q15_NP, TANH_LUT_Q15_NP = build_sigmoid_tanh_luts_q15()


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _ste_floor(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x) - x).detach()


def _ste_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return x + (torch.clamp(x, lo, hi) - x).detach()


def quantize_to_q(x: torch.Tensor, q_bits: int, signed: bool = True) -> torch.Tensor:
    """Fake-quantize float tensor to int16 Q{q_bits} with STE."""
    scale = float(1 << q_bits)
    lo = -32768.0 if signed else 0.0
    hi = 32767.0
    q = _ste_clamp(_ste_round(x * scale), lo, hi)
    return q / scale


def lut_activation_q15(x: torch.Tensor, lut_q15: torch.Tensor, kind: str, qat: bool) -> torch.Tensor:
    """Exact 64-interval piecewise-linear Q15 LUT in QAT mode (smooth sigmoid/tanh gradient via STE)."""
    smooth = torch.sigmoid(x) if kind == "sigmoid" else torch.tanh(x)
    if not qat:
        return smooth

    # Exact integer Q11 -> Q15 LUT lookup matching int_infer.py & HiFi3 C
    with torch.no_grad():
        x_q11 = torch.clamp(torch.round(x * 2048.0), -LUT_X_MAX_Q11, LUT_X_MAX_Q11).to(torch.int64)
        u = x_q11 + LUT_X_MAX_Q11  # [0, 32768]
        idx = torch.clamp(u >> 9, 0, LUT_INTERVALS - 1)
        frac = u - (idx << 9)      # [0, 512]
        y0 = lut_q15[idx].to(torch.int64)
        y1 = lut_q15[idx + 1].to(torch.int64)
        y_q15 = y0 + (((y1 - y0) * frac + 256) >> 9)
        y_f = y_q15.to(x.dtype) / float(Q15_UNIT)
    return smooth + (y_f - smooth).detach()


def compute_power2_weight_q(weight: torch.Tensor, min_q: int = 4, max_q: int = 9) -> int:
    """Pick power-of-2 INT8 weight shift exponent w_q so max(|W| * 2^w_q) <= 127."""
    max_abs = float(weight.detach().abs().max().item())
    if max_abs < 1.0e-6:
        return max_q
    raw_q = int(math.floor(math.log2(127.0 / max_abs)))
    return max(min_q, min(max_q, raw_q))


class QuantLinear(nn.Module):
    """HiFi3 INT8-weight / INT16-activation Linear layer with power-of-2 shift scaling."""

    def __init__(self, in_features: int, out_features: int, in_q: int = 11, out_q: int = 11) -> None:
        super().__init__()
        if in_features % 4 != 0 or out_features % 4 != 0:
            raise ValueError(f"HiFi3 SIMD requires multiples of 4, got ({in_features}, {out_features})")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_q = int(in_q)
        self.out_q = int(out_q)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer("w_q", torch.tensor(6, dtype=torch.int32))
        self.qat_enabled: bool = False
        self.scale_frozen: bool = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def refresh_w_q(self) -> int:
        # Ensure rshift = in_q + w_q - out_q >= 1
        min_q = max(4, self.out_q - self.in_q + 1)
        q = compute_power2_weight_q(self.weight, min_q=min_q, max_q=9)
        self.w_q.fill_(q)
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return F.linear(x, self.weight, self.bias)

        if self.training and not self.scale_frozen:
            self.refresh_w_q()

        wq = int(self.w_q.item())
        rshift = self.in_q + wq - self.out_q
        if rshift < 1:
            wq = self.out_q - self.in_q + 1
            self.w_q.fill_(wq)
            rshift = 1

        in_scale = float(1 << self.in_q)
        w_scale = float(1 << wq)
        out_scale = float(1 << self.out_q)

        x_int = _ste_clamp(_ste_round(x * in_scale), -32768.0, 32767.0)
        w_int = _ste_clamp(_ste_round(self.weight * w_scale), -127.0, 127.0)
        b_int = _ste_clamp(_ste_round(self.bias * out_scale), -32768.0, 32767.0)

        # Fast pure-float32 STE during training (4-8x faster on T4/L4/A100);
        # exact float64 53-bit integer dot product in eval() for 0 LSB parity with int_infer.py
        dot_f = F.linear(x_int, w_int, None)
        shift_div = float(1 << rshift)
        half = float(1 << (rshift - 1))
        if self.training:
            y_int = _ste_clamp(_ste_floor((dot_f + half) / shift_div) + b_int, -32768.0, 32767.0)
        else:
            y_smooth = torch.clamp((dot_f + half) / shift_div + b_int, -32768.0, 32767.0)
            with torch.no_grad():
                dot_exact = F.linear(x_int.detach().double(), w_int.detach().double(), None)
                y_exact = torch.clamp(
                    torch.floor((dot_exact + half) / shift_div) + b_int.detach().double(),
                    -32768.0,
                    32767.0,
                ).to(x.dtype)
            y_int = y_smooth + (y_exact - y_smooth).detach()
        return y_int / out_scale

    def export_quantized(self) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Return ``(w_int8 [out, in], b_int16 [out], w_q, rshift)``."""
        if not self.scale_frozen:
            self.refresh_w_q()
        wq = int(self.w_q.item())
        rshift = self.in_q + wq - self.out_q
        w_i8 = np.clip(np.round(self.weight.detach().cpu().numpy() * float(1 << wq)), -127, 127).astype(np.int8)
        b_i16 = np.clip(np.round(self.bias.detach().cpu().numpy() * float(1 << self.out_q)), -32768, 32767).astype(np.int16)
        return w_i8, b_i16, wq, rshift


class QuantGRUCell(nn.Module):
    """HiFi3-exact reset-after-projection GRU cell (INT8 weights, Q11 gates, Q15 state, 64-pt LUT)."""

    def __init__(self, input_size: int, hidden_size: int, in_q: int = 11, act_q: int = 11) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.in_q = int(in_q)
        self.act_q = int(act_q)

        self.ih = QuantLinear(input_size, 3 * hidden_size, in_q=in_q, out_q=act_q)
        self.hh = QuantLinear(hidden_size, 3 * hidden_size, in_q=15, out_q=act_q)
        self.register_buffer("sigmoid_lut", torch.from_numpy(SIGMOID_LUT_Q15_NP.astype(np.int32)))
        self.register_buffer("tanh_lut", torch.from_numpy(TANH_LUT_Q15_NP.astype(np.int32)))
        self.qat_enabled: bool = False

    def set_qat(self, enabled: bool, freeze_scales: bool = False) -> None:
        self.qat_enabled = bool(enabled)
        self.ih.qat_enabled = bool(enabled)
        self.hh.qat_enabled = bool(enabled)
        self.ih.scale_frozen = bool(freeze_scales)
        self.hh.scale_frozen = bool(freeze_scales)
        if enabled:
            self.ih.refresh_w_q()
            self.hh.refresh_w_q()

    def step_with_gx(self, gx: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Run one GRU step given precomputed input projection ``gx = self.ih(x)``."""
        gh = self.hh(h_prev)
        zx, rx, nx = gx.chunk(3, dim=-1)
        zh, rh, nh = gh.chunk(3, dim=-1)

        if not self.qat_enabled:
            z = torch.sigmoid(zx + zh)
            r = torch.sigmoid(rx + rh)
            n = torch.tanh(nx + r * nh)
            return n + z * (h_prev - n)

        act_scale = float(1 << self.act_q)
        z_pre = _ste_clamp(_ste_round((zx + zh) * act_scale), -32768.0, 32767.0) / act_scale
        r_pre = _ste_clamp(_ste_round((rx + rh) * act_scale), -32768.0, 32767.0) / act_scale

        z = lut_activation_q15(z_pre, self.sigmoid_lut, "sigmoid", qat=True)
        r = lut_activation_q15(r_pre, self.sigmoid_lut, "sigmoid", qat=True)

        # rh_q11 = (r_q15 * n_h_q11 + 16384) >> 15
        r_q15 = _ste_round(r * float(Q15_UNIT))
        nh_q11 = _ste_round(nh * act_scale)
        rh_q11 = _ste_floor((r_q15 * nh_q11 + 16384.0) / float(Q15_UNIT))
        nx_q11 = _ste_round(nx * act_scale)
        n_pre = _ste_clamp(nx_q11 + rh_q11, -32768.0, 32767.0) / act_scale

        n = lut_activation_q15(n_pre, self.tanh_lut, "tanh", qat=True)

        # h_new_q15 = n_q15 + ((z_q15 * (h_prev_q15 - n_q15) + 16384) >> 15)
        z_q15 = _ste_round(z * float(Q15_UNIT))
        n_q15 = _ste_round(n * float(Q15_UNIT))
        hp_q15 = _ste_clamp(_ste_round(h_prev * float(Q15_UNIT)), -32768.0, 32767.0)
        h_new_q15 = _ste_clamp(n_q15 + _ste_floor((z_q15 * (hp_q15 - n_q15) + 16384.0) / float(Q15_UNIT)), -32768.0, 32767.0)
        return h_new_q15 / float(Q15_UNIT)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.step_with_gx(self.ih(x), h_prev)
