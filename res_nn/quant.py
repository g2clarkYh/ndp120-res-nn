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

# HiFi3 INT8 weight exponent bounds: guarantees int16 * int8 right-shift >= 1 and avoids underflow
MIN_WEIGHT_Q = 4
MAX_WEIGHT_Q = 9
INT8_SYM_MAX = 127.0          # symmetric [-127, 127] avoids -128 signed overflow in HiFi3 SIMD pairs
WEIGHT_SCALE_EPS = 1.0e-6     # floor for near-zero weights during log2 scale calibration
INT16_MIN = -32768.0
INT16_MAX = 32767.0
Q11_SCALE = 2048.0
LUT_STEP_SHIFT = 9            # 2^9 = 512 Q11 units per LUT interval (0.25)
LUT_HALF_STEP = 256           # 512 / 2 for nearest rounding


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
    lo = INT16_MIN if signed else 0.0
    q = _ste_clamp(_ste_round(x * scale), lo, INT16_MAX)
    return q / scale


def lut_activation_q15(x: torch.Tensor, lut_q15: torch.Tensor, kind: str, qat: bool) -> torch.Tensor:
    """Exact 64-interval piecewise-linear Q15 LUT in QAT mode (smooth sigmoid/tanh gradient via STE)."""
    smooth = torch.sigmoid(x) if kind == "sigmoid" else torch.tanh(x)
    if not qat:
        return smooth

    # Exact integer Q11 -> Q15 LUT lookup matching int_infer.py & HiFi3 C
    with torch.no_grad():
        x_q11 = torch.clamp(torch.round(x * Q11_SCALE), -LUT_X_MAX_Q11, LUT_X_MAX_Q11).to(torch.int64)
        u = x_q11 + LUT_X_MAX_Q11  # [0, 32768]
        idx = torch.clamp(u >> LUT_STEP_SHIFT, 0, LUT_INTERVALS - 1)
        frac = u - (idx << LUT_STEP_SHIFT)      # [0, 512]
        idx_flat = idx.reshape(-1)
        y0 = lut_q15.gather(0, idx_flat).view_as(idx).to(torch.int64)
        y1 = lut_q15.gather(0, idx_flat + 1).view_as(idx).to(torch.int64)
        y_q15 = y0 + (((y1 - y0) * frac + LUT_HALF_STEP) >> LUT_STEP_SHIFT)
        y_f = y_q15.to(x.dtype) / float(Q15_UNIT)
    return smooth + (y_f - smooth).detach()


def compute_power2_weight_q_tensor(
    weight: torch.Tensor,
    min_q: int = MIN_WEIGHT_Q,
    max_q: int = MAX_WEIGHT_Q,
) -> torch.Tensor:
    """On-device power-of-2 INT8 weight shift exponent w_q (zero GPU->CPU sync)."""
    max_abs = weight.detach().abs().amax().clamp_min(WEIGHT_SCALE_EPS)
    raw_q = torch.floor(torch.log2(INT8_SYM_MAX / max_abs)).to(torch.int32)
    return torch.clamp(raw_q, min=min_q, max=max_q)


def compute_power2_weight_q(weight: torch.Tensor, min_q: int = MIN_WEIGHT_Q, max_q: int = MAX_WEIGHT_Q) -> int:
    """Pick power-of-2 INT8 weight shift exponent w_q so max(|W| * 2^w_q) <= 127."""
    return int(compute_power2_weight_q_tensor(weight, min_q=min_q, max_q=max_q).item())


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
        self.register_buffer("w_q", torch.zeros((), dtype=torch.int32))
        self.qat_enabled: bool = False
        self.scale_frozen: bool = False
        self.exact_int: bool = True
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)
        self.refresh_w_q()

    @property
    def min_weight_q(self) -> int:
        return max(MIN_WEIGHT_Q, self.out_q - self.in_q + 1)

    def refresh_w_q(self) -> None:
        """Calibrate w_q on-device so rshift = in_q + w_q - out_q >= 1 with zero .item() sync."""
        q_t = compute_power2_weight_q_tensor(self.weight, min_q=self.min_weight_q, max_q=MAX_WEIGHT_Q)
        self.w_q.copy_(q_t)

    def _effective_q_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        wq_t = torch.clamp(self.w_q, min=self.min_weight_q, max=MAX_WEIGHT_Q)
        rshift_t = wq_t + (self.in_q - self.out_q)
        return wq_t, rshift_t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return F.linear(x, self.weight, self.bias)

        if self.training and not self.scale_frozen:
            self.refresh_w_q()

        wq_t, rshift_t = self._effective_q_tensors()
        in_scale = float(1 << self.in_q)
        out_scale = float(1 << self.out_q)
        w_scale = torch.exp2(wq_t.to(x.dtype))

        x_int = _ste_clamp(_ste_round(x * in_scale), INT16_MIN, INT16_MAX)
        w_int = _ste_clamp(_ste_round(self.weight * w_scale), -INT8_SYM_MAX, INT8_SYM_MAX)
        b_int = _ste_clamp(_ste_round(self.bias * out_scale), INT16_MIN, INT16_MAX)

        # Fast pure-float32 STE during training or fast val; exact float64 53-bit integer dot product when exact_int=True
        dot_f = F.linear(x_int, w_int, None)
        shift_div = torch.exp2(rshift_t.to(x.dtype))
        half = 0.5 * shift_div
        if self.training or not self.exact_int:
            y_int = _ste_clamp(_ste_floor((dot_f + half) / shift_div) + b_int, INT16_MIN, INT16_MAX)
        else:
            y_smooth = torch.clamp((dot_f + half) / shift_div + b_int, INT16_MIN, INT16_MAX)
            with torch.no_grad():
                shift_d = torch.exp2(rshift_t.to(torch.float64))
                half_d = 0.5 * shift_d
                w_d = w_int.detach().double()
                b_d = b_int.detach().double()
                x_2d = x_int.detach().reshape(-1, self.in_features)
                y_2d = torch.empty((x_2d.shape[0], self.out_features), device=x.device, dtype=x.dtype)
                step = 65536
                for s in range(0, x_2d.shape[0], step):
                    e = min(s + step, x_2d.shape[0])
                    blk = F.linear(x_2d[s:e].double(), w_d, None)
                    blk.add_(half_d).div_(shift_d).floor_().add_(b_d).clamp_(INT16_MIN, INT16_MAX)
                    y_2d[s:e] = blk.to(x.dtype)
                y_exact = y_2d.reshape(dot_f.shape)
            y_int = y_smooth + (y_exact - y_smooth).detach()
        return y_int / out_scale

    def export_quantized(self) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Return ``(w_int8 [out, in], b_int16 [out], w_q, rshift)`` without mutating frozen scales."""
        if not self.scale_frozen:
            self.refresh_w_q()
        wq_t, rshift_t = self._effective_q_tensors()
        wq = int(wq_t.item())
        rshift = int(rshift_t.item())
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
        if enabled and not freeze_scales:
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
