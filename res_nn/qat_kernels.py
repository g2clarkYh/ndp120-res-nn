"""High-speed pure-float32 and Triton-fused QAT GRU scan kernels with runtime self-verification."""
from __future__ import annotations

import inspect
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .quant import (
    INT16_MAX,
    INT16_MIN,
    LUT_INTERVALS,
    LUT_X_MAX_Q11,
    Q11_SCALE,
    Q15_UNIT,
    SIGMOID_LUT_Q15_NP,
    TANH_LUT_Q15_NP,
)

Q15_SCALE_F = float(Q15_UNIT)
Q15_HALF_F = float(Q15_UNIT // 2)
INV_Q15_F = 1.0 / Q15_SCALE_F
INV_LUT_STEP_F = 1.0 / 512.0
LUT_DERIV_SCALE = Q15_SCALE_F / Q11_SCALE  # 16.0: d(Q15)/d(Q11) scale factor

_SIG_Y0_CPU = torch.from_numpy(SIGMOID_LUT_Q15_NP[:-1].astype("float32"))
_SIG_DY_CPU = torch.from_numpy((SIGMOID_LUT_Q15_NP[1:].astype("int32") - SIGMOID_LUT_Q15_NP[:-1].astype("int32")).astype("float32"))
_TANH_Y0_CPU = torch.from_numpy(TANH_LUT_Q15_NP[:-1].astype("float32"))
_TANH_DY_CPU = torch.from_numpy((TANH_LUT_Q15_NP[1:].astype("int32") - TANH_LUT_Q15_NP[:-1].astype("int32")).astype("float32"))

_LUT_DEVICE_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_TRITON_VERIFIED: Dict[Tuple[str, int], bool] = {}

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _DOT_HAS_INPUT_PRECISION = "input_precision" in inspect.signature(tl.dot).parameters
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _DOT_HAS_INPUT_PRECISION = False


def get_float32_luts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(sig_y0, sig_dy, tanh_y0, tanh_dy)`` float32 tensors on ``device``."""
    key = str(device)
    cached = _LUT_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    pair = (
        _SIG_Y0_CPU.to(device),
        _SIG_DY_CPU.to(device),
        _TANH_Y0_CPU.to(device),
        _TANH_DY_CPU.to(device),
    )
    _LUT_DEVICE_CACHE[key] = pair
    return pair


def lut_q15_from_q11_f32(
    x_q11: torch.Tensor,
    y0_tbl: torch.Tensor,
    dy_tbl: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact piecewise-linear Q15 LUT using pure float32 + int32 index_select (zero int64)."""
    x_r = torch.clamp(torch.round(x_q11), -float(LUT_X_MAX_Q11), float(LUT_X_MAX_Q11))
    u = x_r + float(LUT_X_MAX_Q11)
    idx = torch.clamp(torch.floor(u * INV_LUT_STEP_F), 0.0, float(LUT_INTERVALS - 1))
    frac = u - idx * 512.0
    idx32 = idx.to(torch.int32).reshape(-1)
    y0 = torch.index_select(y0_tbl, 0, idx32).view_as(x_q11)
    dy = torch.index_select(dy_tbl, 0, idx32).view_as(x_q11)
    return y0 + torch.floor((dy * frac + 256.0) * INV_LUT_STEP_F)


def _pytorch_gru_fwd(
    gx_q11: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    shift_div: torch.Tensor,
    h0_int: torch.Tensor,
    sig_y0: torch.Tensor,
    sig_dy: torch.Tensor,
    tanh_y0: torch.Tensor,
    tanh_dy: torch.Tensor,
) -> torch.Tensor:
    T, N, H3 = gx_q11.shape
    H = H3 // 3
    if T == 0:
        return gx_q11.new_zeros((0, N, H))
    inv_shift = 1.0 / shift_div
    half = 0.5 * shift_div
    w_t = w_hh_int.t().contiguous()
    hs = torch.empty((T, N, H), device=gx_q11.device, dtype=gx_q11.dtype)
    h = h0_int
    for t in range(T):
        dot_h = torch.mm(h, w_t)
        gh = torch.clamp(torch.floor((dot_h + half) * inv_shift) + b_hh_int, INT16_MIN, INT16_MAX)
        gx_t = gx_q11[t]
        zr_pre = torch.clamp(gx_t[:, : 2 * H] + gh[:, : 2 * H], INT16_MIN, INT16_MAX)
        zr_q15 = lut_q15_from_q11_f32(zr_pre, sig_y0, sig_dy)
        z_q15 = zr_q15[:, :H]
        r_q15 = zr_q15[:, H:]
        nh = gh[:, 2 * H :]
        rh_q11 = torch.floor((r_q15 * nh + Q15_HALF_F) * INV_Q15_F)
        n_pre = torch.clamp(gx_t[:, 2 * H :] + rh_q11, INT16_MIN, INT16_MAX)
        n_q15 = lut_q15_from_q11_f32(n_pre, tanh_y0, tanh_dy)
        delta = torch.floor((z_q15 * (h - n_q15) + Q15_HALF_F) * INV_Q15_F)
        h = torch.clamp(n_q15 + delta, INT16_MIN, INT16_MAX)
        hs[t] = h
    return hs


def _pytorch_gru_bwd(
    gx_q11: torch.Tensor,
    h0_int: torch.Tensor,
    hs_int: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    shift_div: torch.Tensor,
    sig_y0: torch.Tensor,
    sig_dy: torch.Tensor,
    tanh_y0: torch.Tensor,
    tanh_dy: torch.Tensor,
    d_hs_int: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, N, H3 = gx_q11.shape
    H = H3 // 3
    if T == 0:
        return (
            torch.zeros_like(gx_q11),
            torch.zeros_like(w_hh_int),
            torch.zeros_like(b_hh_int),
            torch.zeros_like(h0_int),
        )
    inv_shift = 1.0 / shift_div
    half = 0.5 * shift_div
    w_t = w_hh_int.t().contiguous()
    d_gx = torch.empty_like(gx_q11)
    d_w = torch.zeros_like(w_hh_int)
    d_b = torch.zeros_like(b_hh_int)
    d_h_next = torch.zeros_like(h0_int)

    for t in range(T - 1, -1, -1):
        d_h = d_hs_int[t] + d_h_next
        h_prev = hs_int[t - 1] if t > 0 else h0_int

        dot_h = torch.mm(h_prev, w_t)
        gh = torch.clamp(torch.floor((dot_h + half) * inv_shift) + b_hh_int, INT16_MIN, INT16_MAX)
        gx_t = gx_q11[t]
        zr_pre = torch.clamp(gx_t[:, : 2 * H] + gh[:, : 2 * H], INT16_MIN, INT16_MAX)
        zr_q15 = lut_q15_from_q11_f32(zr_pre, sig_y0, sig_dy)
        z_q15 = zr_q15[:, :H]
        r_q15 = zr_q15[:, H:]
        nh = gh[:, 2 * H :]
        rh_q11 = torch.floor((r_q15 * nh + Q15_HALF_F) * INV_Q15_F)
        n_pre = torch.clamp(gx_t[:, 2 * H :] + rh_q11, INT16_MIN, INT16_MAX)
        n_q15 = lut_q15_from_q11_f32(n_pre, tanh_y0, tanh_dy)

        z_f = z_q15 * INV_Q15_F
        r_f = r_q15 * INV_Q15_F
        n_f = n_q15 * INV_Q15_F

        d_n_q15 = d_h * (1.0 - z_f)
        d_z_q15 = d_h * ((h_prev - n_q15) * INV_Q15_F)
        d_h_from_z = d_h * z_f

        d_n_pre = d_n_q15 * (LUT_DERIV_SCALE * (1.0 - n_f * n_f))
        d_r_q15 = d_n_pre * (nh * INV_Q15_F)
        d_gh_n = d_n_pre * r_f

        d_z_pre = d_z_q15 * (LUT_DERIV_SCALE * z_f * (1.0 - z_f))
        d_r_pre = d_r_q15 * (LUT_DERIV_SCALE * r_f * (1.0 - r_f))

        d_gh = torch.cat([d_z_pre, d_r_pre, d_gh_n], dim=-1)
        d_gx[t] = torch.cat([d_z_pre, d_r_pre, d_n_pre], dim=-1)

        d_b.add_(d_gh.sum(dim=0))
        d_dot = d_gh * inv_shift
        d_w.addmm_(d_dot.t(), h_prev)
        d_h_next = d_h_from_z + torch.mm(d_dot, w_hh_int)

    return d_gx, d_w, d_b, d_h_next


if _HAS_TRITON:
    _tl_floor = tl.floor if hasattr(tl, "floor") else tl.math.floor
    if _DOT_HAS_INPUT_PRECISION:
        @triton.jit
        def _tl_dot_f32(a, b):
            return tl.dot(a, b, input_precision="ieee")
    else:
        @triton.jit
        def _tl_dot_f32(a, b):
            return tl.dot(a, b, allow_tf32=False)

    @triton.jit
    def _triton_lut_q15(x_f, y0_ptr, dy_ptr):
        x_c = tl.minimum(tl.maximum(x_f, -16384.0), 16384.0)
        u = x_c + 16384.0
        idx = tl.minimum(_tl_floor(u * (1.0 / 512.0)), 63.0).to(tl.int32)
        frac = u - idx.to(tl.float32) * 512.0
        y0 = tl.load(y0_ptr + idx)
        dy = tl.load(dy_ptr + idx)
        return y0 + _tl_floor((dy * frac + 256.0) * (1.0 / 512.0))

    @triton.jit
    def _qat_gru_fwd_kernel(
        gx_ptr,
        h0_ptr,
        w_ptr,
        b_ptr,
        shift_ptr,
        sig_y0_ptr,
        sig_dy_ptr,
        tanh_y0_ptr,
        tanh_dy_ptr,
        hs_ptr,
        T,
        N,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, H)
        mask_n = offs_n < N

        shift_div = tl.load(shift_ptr)
        inv_shift = 1.0 / shift_div
        half = 0.5 * shift_div

        # Load transposed (H, H) gate weight tiles once into registers
        w_offs = offs_h[:, None] * H + offs_h[None, :]
        wz_t = tl.trans(tl.load(w_ptr + w_offs))
        wr_t = tl.trans(tl.load(w_ptr + H * H + w_offs))
        wn_t = tl.trans(tl.load(w_ptr + 2 * H * H + w_offs))

        bz = tl.load(b_ptr + offs_h)[None, :]
        br = tl.load(b_ptr + H + offs_h)[None, :]
        bn = tl.load(b_ptr + 2 * H + offs_h)[None, :]

        h_offs = offs_n[:, None] * H + offs_h[None, :]
        h = tl.load(h0_ptr + h_offs, mask=mask_n[:, None], other=0.0)

        stride_gx_t = N * (3 * H)
        stride_hs_t = N * H
        gx_base = offs_n[:, None] * (3 * H) + offs_h[None, :]

        for t in range(T):
            dot_z = _tl_dot_f32(h, wz_t)
            dot_r = _tl_dot_f32(h, wr_t)
            dot_n = _tl_dot_f32(h, wn_t)

            gh_z = tl.minimum(tl.maximum(_tl_floor((dot_z + half) * inv_shift) + bz, -32768.0), 32767.0)
            gh_r = tl.minimum(tl.maximum(_tl_floor((dot_r + half) * inv_shift) + br, -32768.0), 32767.0)
            gh_n = tl.minimum(tl.maximum(_tl_floor((dot_n + half) * inv_shift) + bn, -32768.0), 32767.0)

            t_gx = t * stride_gx_t + gx_base
            gx_z = tl.load(gx_ptr + t_gx, mask=mask_n[:, None], other=0.0)
            gx_r = tl.load(gx_ptr + t_gx + H, mask=mask_n[:, None], other=0.0)
            gx_n = tl.load(gx_ptr + t_gx + 2 * H, mask=mask_n[:, None], other=0.0)

            z_pre = tl.minimum(tl.maximum(gx_z + gh_z, -32768.0), 32767.0)
            r_pre = tl.minimum(tl.maximum(gx_r + gh_r, -32768.0), 32767.0)
            z_q15 = _triton_lut_q15(z_pre, sig_y0_ptr, sig_dy_ptr)
            r_q15 = _triton_lut_q15(r_pre, sig_y0_ptr, sig_dy_ptr)

            rh_q11 = _tl_floor((r_q15 * gh_n + 16384.0) * (1.0 / 32768.0))
            n_pre = tl.minimum(tl.maximum(gx_n + rh_q11, -32768.0), 32767.0)
            n_q15 = _triton_lut_q15(n_pre, tanh_y0_ptr, tanh_dy_ptr)

            delta = _tl_floor((z_q15 * (h - n_q15) + 16384.0) * (1.0 / 32768.0))
            h = tl.minimum(tl.maximum(n_q15 + delta, -32768.0), 32767.0)
            tl.store(hs_ptr + t * stride_hs_t + h_offs, h, mask=mask_n[:, None])

    @triton.jit
    def _qat_gru_bwd_kernel(
        gx_ptr,
        h0_ptr,
        hs_ptr,
        w_ptr,
        b_ptr,
        shift_ptr,
        sig_y0_ptr,
        sig_dy_ptr,
        tanh_y0_ptr,
        tanh_dy_ptr,
        d_hs_ptr,
        d_gx_ptr,
        d_w_ptr,
        d_b_ptr,
        d_h0_ptr,
        T,
        N,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_h = tl.arange(0, H)
        mask_n = offs_n < N

        shift_div = tl.load(shift_ptr)
        inv_shift = 1.0 / shift_div
        half = 0.5 * shift_div

        w_offs = offs_h[:, None] * H + offs_h[None, :]
        wz = tl.load(w_ptr + w_offs)
        wr = tl.load(w_ptr + H * H + w_offs)
        wn = tl.load(w_ptr + 2 * H * H + w_offs)
        wz_t = tl.trans(wz)
        wr_t = tl.trans(wr)
        wn_t = tl.trans(wn)

        bz = tl.load(b_ptr + offs_h)[None, :]
        br = tl.load(b_ptr + H + offs_h)[None, :]
        bn = tl.load(b_ptr + 2 * H + offs_h)[None, :]

        h_offs = offs_n[:, None] * H + offs_h[None, :]
        h0_tile = tl.load(h0_ptr + h_offs, mask=mask_n[:, None], other=0.0)

        stride_gx_t = N * (3 * H)
        stride_hs_t = N * H
        gx_base = offs_n[:, None] * (3 * H) + offs_h[None, :]

        d_h_next = tl.zeros((BLOCK_N, H), dtype=tl.float32)
        d_wz_acc = tl.zeros((H, H), dtype=tl.float32)
        d_wr_acc = tl.zeros((H, H), dtype=tl.float32)
        d_wn_acc = tl.zeros((H, H), dtype=tl.float32)
        d_bz_acc = tl.zeros((H,), dtype=tl.float32)
        d_br_acc = tl.zeros((H,), dtype=tl.float32)
        d_bn_acc = tl.zeros((H,), dtype=tl.float32)

        for rev_t in range(T):
            t = T - 1 - rev_t
            d_h = tl.load(d_hs_ptr + t * stride_hs_t + h_offs, mask=mask_n[:, None], other=0.0) + d_h_next
            d_h = tl.where(mask_n[:, None], d_h, 0.0)

            if t > 0:
                h_prev = tl.load(hs_ptr + (t - 1) * stride_hs_t + h_offs, mask=mask_n[:, None], other=0.0)
            else:
                h_prev = h0_tile

            dot_z = _tl_dot_f32(h_prev, wz_t)
            dot_r = _tl_dot_f32(h_prev, wr_t)
            dot_n = _tl_dot_f32(h_prev, wn_t)

            gh_z = tl.minimum(tl.maximum(_tl_floor((dot_z + half) * inv_shift) + bz, -32768.0), 32767.0)
            gh_r = tl.minimum(tl.maximum(_tl_floor((dot_r + half) * inv_shift) + br, -32768.0), 32767.0)
            gh_n = tl.minimum(tl.maximum(_tl_floor((dot_n + half) * inv_shift) + bn, -32768.0), 32767.0)

            t_gx = t * stride_gx_t + gx_base
            gx_z = tl.load(gx_ptr + t_gx, mask=mask_n[:, None], other=0.0)
            gx_r = tl.load(gx_ptr + t_gx + H, mask=mask_n[:, None], other=0.0)
            gx_n = tl.load(gx_ptr + t_gx + 2 * H, mask=mask_n[:, None], other=0.0)

            z_pre = tl.minimum(tl.maximum(gx_z + gh_z, -32768.0), 32767.0)
            r_pre = tl.minimum(tl.maximum(gx_r + gh_r, -32768.0), 32767.0)
            z_q15 = _triton_lut_q15(z_pre, sig_y0_ptr, sig_dy_ptr)
            r_q15 = _triton_lut_q15(r_pre, sig_y0_ptr, sig_dy_ptr)

            rh_q11 = _tl_floor((r_q15 * gh_n + 16384.0) * (1.0 / 32768.0))
            n_pre = tl.minimum(tl.maximum(gx_n + rh_q11, -32768.0), 32767.0)
            n_q15 = _triton_lut_q15(n_pre, tanh_y0_ptr, tanh_dy_ptr)

            z_f = z_q15 * (1.0 / 32768.0)
            r_f = r_q15 * (1.0 / 32768.0)
            n_f = n_q15 * (1.0 / 32768.0)

            d_n_q15 = d_h * (1.0 - z_f)
            d_z_q15 = d_h * ((h_prev - n_q15) * (1.0 / 32768.0))
            d_h_from_z = d_h * z_f

            d_n_pre = tl.where(mask_n[:, None], d_n_q15 * (16.0 * (1.0 - n_f * n_f)), 0.0)
            d_r_q15 = d_n_pre * (gh_n * (1.0 / 32768.0))
            d_gh_n = tl.where(mask_n[:, None], d_n_pre * r_f, 0.0)

            d_gh_z = tl.where(mask_n[:, None], d_z_q15 * (16.0 * z_f * (1.0 - z_f)), 0.0)
            d_gh_r = tl.where(mask_n[:, None], d_r_q15 * (16.0 * r_f * (1.0 - r_f)), 0.0)

            tl.store(d_gx_ptr + t_gx, d_gh_z, mask=mask_n[:, None])
            tl.store(d_gx_ptr + t_gx + H, d_gh_r, mask=mask_n[:, None])
            tl.store(d_gx_ptr + t_gx + 2 * H, d_n_pre, mask=mask_n[:, None])

            d_bz_acc += tl.sum(d_gh_z, axis=0)
            d_br_acc += tl.sum(d_gh_r, axis=0)
            d_bn_acc += tl.sum(d_gh_n, axis=0)

            d_dot_z = d_gh_z * inv_shift
            d_dot_r = d_gh_r * inv_shift
            d_dot_n = d_gh_n * inv_shift

            d_wz_acc += _tl_dot_f32(tl.trans(d_dot_z), h_prev)
            d_wr_acc += _tl_dot_f32(tl.trans(d_dot_r), h_prev)
            d_wn_acc += _tl_dot_f32(tl.trans(d_dot_n), h_prev)

            d_h_next = (
                d_h_from_z
                + _tl_dot_f32(d_dot_z, wz)
                + _tl_dot_f32(d_dot_r, wr)
                + _tl_dot_f32(d_dot_n, wn)
            )

        tl.store(d_h0_ptr + h_offs, d_h_next, mask=mask_n[:, None])
        tl.atomic_add(d_w_ptr + w_offs, d_wz_acc)
        tl.atomic_add(d_w_ptr + H * H + w_offs, d_wr_acc)
        tl.atomic_add(d_w_ptr + 2 * H * H + w_offs, d_wn_acc)
        tl.atomic_add(d_b_ptr + offs_h, d_bz_acc)
        tl.atomic_add(d_b_ptr + H + offs_h, d_br_acc)
        tl.atomic_add(d_b_ptr + 2 * H + offs_h, d_bn_acc)


def _triton_block_n(H: int) -> int:
    return 64 if H <= 16 else 16


def _triton_gru_fwd(
    gx_q11: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    shift_div: torch.Tensor,
    h0_int: torch.Tensor,
    sig_y0: torch.Tensor,
    sig_dy: torch.Tensor,
    tanh_y0: torch.Tensor,
    tanh_dy: torch.Tensor,
) -> torch.Tensor:
    T, N, H3 = gx_q11.shape
    H = H3 // 3
    if T == 0:
        return gx_q11.new_zeros((0, N, H))
    hs = torch.empty((T, N, H), device=gx_q11.device, dtype=torch.float32)
    block_n = _triton_block_n(H)
    grid = ((N + block_n - 1) // block_n,)
    _qat_gru_fwd_kernel[grid](
        gx_q11, h0_int, w_hh_int, b_hh_int, shift_div,
        sig_y0, sig_dy, tanh_y0, tanh_dy,
        hs, T, N, H=H, BLOCK_N=block_n,
        num_warps=4,
    )
    return hs


def _triton_gru_bwd(
    gx_q11: torch.Tensor,
    h0_int: torch.Tensor,
    hs_int: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    shift_div: torch.Tensor,
    sig_y0: torch.Tensor,
    sig_dy: torch.Tensor,
    tanh_y0: torch.Tensor,
    tanh_dy: torch.Tensor,
    d_hs_int: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, N, H3 = gx_q11.shape
    H = H3 // 3
    if T == 0:
        return (
            torch.zeros_like(gx_q11),
            torch.zeros_like(w_hh_int),
            torch.zeros_like(b_hh_int),
            torch.zeros_like(h0_int),
        )
    d_gx = torch.empty_like(gx_q11)
    d_w = torch.zeros_like(w_hh_int)
    d_b = torch.zeros_like(b_hh_int)
    d_h0 = torch.empty_like(h0_int)
    block_n = _triton_block_n(H)
    grid = ((N + block_n - 1) // block_n,)
    _qat_gru_bwd_kernel[grid](
        gx_q11, h0_int, hs_int, w_hh_int, b_hh_int, shift_div,
        sig_y0, sig_dy, tanh_y0, tanh_dy,
        d_hs_int, d_gx, d_w, d_b, d_h0,
        T, N, H=H, BLOCK_N=block_n,
        num_warps=4,
    )
    return d_gx, d_w, d_b, d_h0


def _can_use_triton(H: int, device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    if H < 16 or (H & (H - 1)) != 0 or H > 64:
        return False
    key = (str(device), H)
    cached = _TRITON_VERIFIED.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return False

    try:
        with torch.no_grad():
            sig_y0, sig_dy, tanh_y0, tanh_dy = get_float32_luts(device)
            rng_g = torch.Generator(device="cpu").manual_seed(2026)
            T, N = 4, 37
            gx = torch.randint(-4096, 4096, (T, N, 3 * H), generator=rng_g).to(device=device, dtype=torch.float32)
            h0 = torch.randint(-8192, 8192, (N, H), generator=rng_g).to(device=device, dtype=torch.float32)
            w = torch.randint(-64, 64, (3 * H, H), generator=rng_g).to(device=device, dtype=torch.float32)
            b = torch.randint(-512, 512, (3 * H,), generator=rng_g).to(device=device, dtype=torch.float32)
            shift_div = torch.tensor(4096.0, device=device, dtype=torch.float32)
            d_hs = torch.randn((T, N, H), generator=rng_g).to(device=device, dtype=torch.float32)

            hs_pt = _pytorch_gru_fwd(gx, w, b, shift_div, h0, sig_y0, sig_dy, tanh_y0, tanh_dy)
            hs_tr = _triton_gru_fwd(gx, w, b, shift_div, h0, sig_y0, sig_dy, tanh_y0, tanh_dy)
            fwd_err = float((hs_pt - hs_tr).abs().max().item())

            bwd_pt = _pytorch_gru_bwd(gx, h0, hs_pt, w, b, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy, d_hs)
            bwd_tr = _triton_gru_bwd(gx, h0, hs_tr, w, b, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy, d_hs)
            bwd_err = max(float((a - b_).abs().max().item() / (a.abs().max().item() + 1.0e-6)) for a, b_ in zip(bwd_pt, bwd_tr))

            ok = (fwd_err <= 1.0) and (bwd_err <= 1.0e-3)
            _TRITON_VERIFIED[key] = ok
            print(f"[triton-qat] H={H} self-test {'PASSED' if ok else 'FAILED'} (fwd_err={fwd_err:.2f}, bwd_rel={bwd_err:.2e})", flush=True)
            return ok
    except Exception as exc:
        _TRITON_VERIFIED[key] = False
        print(f"[triton-qat] H={H} disabled (fallback to PyTorch float32 scan): {exc}", flush=True)
        return False


class _FastQatGruScanFn(torch.autograd.Function):
    """Whole-sequence QAT GRU scan (Triton fused on CUDA when verified, pure float32 PyTorch fallback)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        gx_q11: torch.Tensor,
        w_hh_int: torch.Tensor,
        b_hh_int: torch.Tensor,
        shift_div: torch.Tensor,
        h0_int: torch.Tensor,
        sig_y0: torch.Tensor,
        sig_dy: torch.Tensor,
        tanh_y0: torch.Tensor,
        tanh_dy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gx_c = gx_q11.contiguous()
        w_c = w_hh_int.contiguous()
        b_c = b_hh_int.contiguous()
        h0_c = h0_int.contiguous()
        H = w_c.shape[1]
        use_triton = _can_use_triton(H, gx_c.device)
        ctx.use_triton = use_triton

        if use_triton:
            hs_int = _triton_gru_fwd(gx_c, w_c, b_c, shift_div, h0_c, sig_y0, sig_dy, tanh_y0, tanh_dy)
        else:
            hs_int = _pytorch_gru_fwd(gx_c, w_c, b_c, shift_div, h0_c, sig_y0, sig_dy, tanh_y0, tanh_dy)

        ctx.save_for_backward(gx_c, h0_c, hs_int, w_c, b_c, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy)
        h_last_int = hs_int[-1] if hs_int.shape[0] > 0 else h0_c
        return hs_int * INV_Q15_F, h_last_int * INV_Q15_F

    @staticmethod
    def backward(ctx, d_hs_out: torch.Tensor, d_h_last_out: Optional[torch.Tensor]):  # type: ignore[override]
        gx_c, h0_c, hs_int, w_c, b_c, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy = ctx.saved_tensors
        if gx_c.shape[0] == 0:
            d_h0 = (d_h_last_out * INV_Q15_F) if d_h_last_out is not None else torch.zeros_like(h0_c)
            return torch.zeros_like(gx_c), torch.zeros_like(w_c), torch.zeros_like(b_c), None, d_h0, None, None, None, None
        d_hs_int = (d_hs_out * INV_Q15_F).contiguous()
        if d_h_last_out is not None:
            d_hs_int[-1] = d_hs_int[-1] + d_h_last_out * INV_Q15_F

        if ctx.use_triton:
            d_gx, d_w, d_b, d_h0 = _triton_gru_bwd(
                gx_c, h0_c, hs_int, w_c, b_c, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy, d_hs_int
            )
        else:
            d_gx, d_w, d_b, d_h0 = _pytorch_gru_bwd(
                gx_c, h0_c, hs_int, w_c, b_c, shift_div, sig_y0, sig_dy, tanh_y0, tanh_dy, d_hs_int
            )
        return d_gx, d_w, d_b, None, d_h0, None, None, None, None


def fast_gru_scan_qat(
    gx_q11_seq: torch.Tensor,
    w_hh_int: torch.Tensor,
    b_hh_int: torch.Tensor,
    shift_div: torch.Tensor,
    h0_int: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute fast QAT GRU recurrence over ``(T, N, 3*H)`` using Triton (CUDA) or float32 PyTorch."""
    sig_y0, sig_dy, tanh_y0, tanh_dy = get_float32_luts(gx_q11_seq.device)
    return _FastQatGruScanFn.apply(
        gx_q11_seq,
        w_hh_int,
        b_hh_int,
        shift_div,
        h0_int,
        sig_y0,
        sig_dy,
        tanh_y0,
        tanh_dy,
    )
