# Copyright (c) 2026 BAAI. All rights reserved.
"""Grouped W8A16 GEMM / GEMV: y = x @ dequant(w).T (+ bias).

Weights are signed int8 ``[N, K]`` (uint8b128 checkpoints are unpacked and
re-centred once at load time) with per-group scales ``[N, K // group]``.
Dequantisation multiplies in fp32 and rounds once to the activation dtype
(gfx11/12 lower bf16*bf16 to a truncating dot instruction).

* M == 1 (decode): row-reduction GEMV, no ``tl.dot`` -- a 1-row ``tl.dot`` on
  gfx11 falls back to scalar FMA; reading each weight byte once is the whole
  cost here.
* M > 1: tiled ``tl.dot`` GEMM, BLOCK_M >= 16 (the WMMA minimum on gfx11).
"""

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _w8a16_gemv_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, b_ptr,
    N, K,
    stride_wn, stride_sn,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    s_rows = s_ptr + offs_n.to(tl.int64)[:, None] * stride_sn
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        x = tl.load(x_ptr + k).to(tl.float32)
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0).to(tl.float32)
        if GROUP >= BLOCK_K:
            s = tl.load(s_rows + k0 // GROUP, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1) * tl.reshape(s, (BLOCK_N,))
        else:
            s = tl.load(s_rows + (k // GROUP)[None, :], mask=mask_n[:, None],
                        other=0.0).to(tl.float32)
            acc += tl.sum(w * s * x[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _w8a16_gemv_mrows_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, b_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_sn, stride_ym,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """2 <= M <= BLOCK_M (small decode batches): each weight row is read once
    and applied to all M activation rows (no tl.dot: M < 16)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_k = tl.arange(0, BLOCK_K)
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    s_rows = s_ptr + offs_n.to(tl.int64)[:, None] * stride_sn
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        x = tl.load(x_rows + k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0).to(tl.float32)
        if GROUP >= BLOCK_K:
            s = tl.load(s_rows + k0 // GROUP, mask=mask_n[:, None], other=0.0).to(tl.float32)
        else:
            s = tl.load(s_rows + (k // GROUP)[None, :], mask=mask_n[:, None],
                        other=0.0).to(tl.float32)
        ws = w * s  # [BN, BK]
        acc += tl.sum(x[:, None, :] * ws[None, :, :], axis=2)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w8a16_gemm_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, b_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_sn, stride_ym,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    s_rows = s_ptr + offs_n.to(tl.int64)[:, None] * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        x = tl.load(x_rows + k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0).to(tl.float32)
        if GROUP >= BLOCK_K:
            s = tl.load(s_rows + k0 // GROUP, mask=mask_n[:, None], other=0.0).to(tl.float32)
        else:
            s = tl.load(s_rows + (k // GROUP)[None, :], mask=mask_n[:, None],
                        other=0.0).to(tl.float32)
        wd = (w * s).to(x.dtype)
        acc += tl.dot(x, tl.trans(wd))
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _pick_gemv_config(N, K, group):
    # One row per program, the whole row (up to 4096) in one K step: on gfx1151
    # (CUDA-graph replay, rotating weights) 12288x2048 / 9216x2048 / 2048x4096
    # run at 199-204 GB/s (94-96% of measured peak) vs 63-127 GB/s with
    # 4-8 rows x 256. Many 1-warp programs keep enough loads in flight; tiny
    # N (e.g. 64) needs 4 warps to have any parallelism at all.
    # FLAGGEMS_W8A16_GEMV_LEGACY=1: the first table (A/B reference)
    if os.environ.get("FLAGGEMS_W8A16_GEMV_LEGACY") == "1":
        return dict(BLOCK_N=8 if N >= 4096 else 4,
                    BLOCK_K=256 if K % 256 == 0 else (128 if K % 128 == 0 else 64),
                    num_warps=4, num_stages=1)
    block_k = 4096
    while block_k > 16 and K % block_k:
        block_k //= 2
    return dict(BLOCK_N=1, BLOCK_K=block_k, num_warps=1 if N >= 1024 else 4,
                num_stages=1)


def _pow2_div(K, cap):
    b = cap
    while b > 16 and K % b:
        b //= 2
    return b


def _pick_mrows_config(M, N, K, group):
    # gfx1151 CUDA-graph sweep (GDN/QSA shapes, rotating weights) vs the
    # 16-row tl.dot path (42-57 GB/s): M<=4 -> 4 rows x whole-row K (<=2048),
    # 140-194 GB/s; M<=8 -> 4 rows x 512 (K<=2048) or 2 rows x 2048 (K>2048);
    # tiny N -> 1 row. Per decode step 25.8 -> 7.3/7.9/9.3 ms at M=2/4/8.
    bm = triton.next_power_of_2(M)
    if N < 128:
        return dict(BLOCK_M=bm, BLOCK_N=1, BLOCK_K=_pow2_div(K, 2048),
                    num_warps=4, num_stages=1)
    if bm == 2 and os.environ.get("FLAGGEMS_W8A16_M2_LEGACY") != "1":
        # gfx1151 cold-weight sweep at M=2 (~/qwen4-fl/t4/opt/sweep_w4_dec.txt):
        # 12288x2048 129.3 -> 122.7 us, 9216x2048 103.8 -> 94.9, 2048x4096 60.0 -> 48.6
        if K >= 4096:
            return dict(BLOCK_M=bm, BLOCK_N=1, BLOCK_K=_pow2_div(K, 4096), num_warps=8, num_stages=1)
        return dict(BLOCK_M=bm, BLOCK_N=8, BLOCK_K=_pow2_div(K, 2048), num_warps=4, num_stages=1)
    if bm <= 4:
        return dict(BLOCK_M=bm, BLOCK_N=4, BLOCK_K=_pow2_div(K, 2048),
                    num_warps=2 if K <= 2048 else 4, num_stages=1)
    if K <= 2048:
        return dict(BLOCK_M=bm, BLOCK_N=4, BLOCK_K=_pow2_div(K, 512),
                    num_warps=1, num_stages=1)
    return dict(BLOCK_M=bm, BLOCK_N=2, BLOCK_K=_pow2_div(K, 2048),
                num_warps=4, num_stages=1)


def _pick_gemm_config(M, N, K, group):
    block_k = 64 if K % 64 == 0 else 32
    if M <= 32:
        return dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=128 if K % 128 == 0 else block_k,
                    GROUP_M=1, num_warps=4, num_stages=1)
    if M <= 256:
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=block_k, GROUP_M=8,
                    num_warps=4, num_stages=1)
    if os.environ.get("FLAGGEMS_W8A16_GEMM_LEGACY") == "1":  # first table (A/B)
        return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=block_k, GROUP_M=8,
                    num_warps=8, num_stages=1)
    # gfx1151 paired sweep (Qwen4 GDN/QSA shapes 12288x2048, 9216x2048,
    # 2048x4096, 64x2048 at M=1000/8000): 64x64x64 / 4 warps / 2 stages is
    # within a few % of the best per shape everywhere; vs 128x128x64/8w:
    # -10..-19% at 1K, -6..-9% at 8K (64-row N: -27..-57%).
    return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64 if K % 64 == 0 else 32, GROUP_M=8,
                num_warps=4, num_stages=2)


MROWS_MAX = 8


def w8a16_gemm(x, w, w_s, group_size, bias=None, config=None):
    """y[M, N] = x[M, K] @ (w[N, K].float() * w_s[N, K // group]).T (+ bias)."""
    logger.debug("GEMS W8A16_GEMM")
    assert x.dim() == 2 and x.stride(1) == 1
    assert w.dtype == torch.int8 and w.stride(1) == 1
    M, K = x.shape
    N = w.shape[0]
    assert w.shape[1] == K, (w.shape, K)
    assert K % group_size == 0 and w_s.shape == (N, K // group_size), (w_s.shape, N, K)
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    has_bias = bias is not None
    b = bias if has_bias else w_s
    with torch.cuda.device(x.device):
        if M == 1:
            cfg = dict(config) if config else _pick_gemv_config(N, K, group_size)
            assert K % cfg["BLOCK_K"] == 0, (K, cfg)
            nw, ns = cfg.pop("num_warps"), cfg.pop("num_stages")
            grid = (triton.cdiv(N, cfg["BLOCK_N"]),)
            _w8a16_gemv_kernel[grid](
                x, w, w_s, y, b, N, K, w.stride(0), w_s.stride(0),
                GROUP=group_size, HAS_BIAS=has_bias,
                num_warps=nw, num_stages=ns, **cfg)
        elif M <= MROWS_MAX and os.environ.get("FLAGGEMS_W8A16_MROWS", "1") == "1":
            cfg = dict(config) if config else _pick_mrows_config(M, N, K, group_size)
            assert K % cfg["BLOCK_K"] == 0 and cfg["BLOCK_M"] >= M, (K, M, cfg)
            nw, ns = cfg.pop("num_warps"), cfg.pop("num_stages")
            grid = (triton.cdiv(N, cfg["BLOCK_N"]),)
            _w8a16_gemv_mrows_kernel[grid](
                x, w, w_s, y, b, M, N, K,
                x.stride(0), w.stride(0), w_s.stride(0), y.stride(0),
                GROUP=group_size, HAS_BIAS=has_bias,
                num_warps=nw, num_stages=ns, **cfg)
        else:
            cfg = dict(config) if config else _pick_gemm_config(M, N, K, group_size)
            assert K % cfg["BLOCK_K"] == 0, (K, cfg)
            nw, ns = cfg.pop("num_warps"), cfg.pop("num_stages")
            grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
            _w8a16_gemm_kernel[grid](
                x, w, w_s, y, b, M, N, K,
                x.stride(0), w.stride(0), w_s.stride(0), y.stride(0),
                GROUP=group_size, HAS_BIAS=has_bias,
                num_warps=nw, num_stages=ns, **cfg)
    return y


def unpack_uint8b128(w_packed: torch.Tensor) -> torch.Tensor:
    """compressed-tensors pack-quantized 8-bit ``[N, K // 4]`` int32 (value j of
    a word at bits 8*j, stored with +128 bias) -> signed int8 ``[N, K]``."""
    shifts = torch.arange(4, device=w_packed.device, dtype=torch.int32) * 8
    u = (w_packed.unsqueeze(-1) >> shifts) & 0xFF
    return (u - 128).to(torch.int8).reshape(w_packed.shape[0], -1).contiguous()
