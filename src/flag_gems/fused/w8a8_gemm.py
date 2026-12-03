# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dynamic-token / per-channel W8A8 INT8 GEMM: y = (x_q @ w_q.T) * s_x * s_w

* ``x_q``  int8 ``[M, K]``, ``s_x`` fp32 ``[M]`` (dynamic per-token, symmetric)
* ``w_q``  int8 ``[N, K]`` (checkpoint layout, K contiguous), ``s_w`` fp32 ``[N]``

Accumulation is exact int32 in both paths, so decode and prefill give the
same bits for the same row.  Prefill uses ``tl.dot`` on int8 operands
(``v_wmma_i32_16x16x16_iu8`` on RDNA3, MFMA i8 on CDNA); small M uses a
bandwidth-bound GEMV that streams each weight row once.
"""

import functools
import os
import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

logger = logging.getLogger(__name__)


@triton.jit
def _w8a8_gemm_kernel(
    x_ptr, w_ptr, sx_ptr, sw_ptr, b_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_ym,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, EVEN_K: tl.constexpr,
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
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        if EVEN_K:
            x = tl.load(x_rows + k[None, :], mask=mask_m[:, None], other=0)
            w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0)
        else:
            km = k < K
            x = tl.load(x_rows + k[None, :], mask=mask_m[:, None] & km[None, :], other=0)
            w = tl.load(w_rows + k[None, :], mask=mask_n[:, None] & km[None, :], other=0)
        acc += tl.dot(x, tl.trans(w), out_dtype=tl.int32)
    sx = tl.load(sx_ptr + offs_m, mask=mask_m, other=0.0)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    if HAS_BIAS:
        y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n[None, :],
             y.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w8a8_gemv_kernel(
    x_ptr, w_ptr, sx_ptr, sw_ptr, b_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_ym,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Small M: each program owns BLOCK_N whole weight rows; int32 products."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    x_rows = x_ptr + offs_m[:, None] * stride_xm
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        x = tl.load(x_rows + k[None, :], mask=mask_m[:, None], other=0).to(tl.int32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    sx = tl.load(sx_ptr + offs_m, mask=mask_m, other=0.0)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    if HAS_BIAS:
        y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
             y.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@functools.lru_cache(maxsize=None)
def _arch(device) -> str:
    try:
        props = torch.cuda.get_device_properties(device)
        return (getattr(props, "gcnArchName", "") or "").split(":")[0]
    except Exception:
        return ""


def _pick_gemv(M, N, K, device):
    """gfx1151 sweep (M=1, HIP-graph GPU time, ~/w8a8-395/sweep_dec.txt):
    one program streams whole rows (K tile up to 2048 bytes).
      12288x2048 150 -> 112 us (225 GB/s), 4096x2048 64 -> 40 us,
      2048x4096 118 -> 40 us (2 rows x 4096, 4 warps; 212 GB/s), 1024x2048 19 -> 13 us."""
    block_m = triton.next_power_of_2(M)
    block_k = 1
    while block_k * 2 <= min(4096, K) and K % (block_k * 2) == 0:
        block_k *= 2
    if K >= 4096:
        block_n, warps = 2, 4
    elif N >= 4096:
        block_n, warps = 2, 2
    elif K >= 1024:
        block_n, warps = 4, 4
    else:
        block_n, warps = 4, 2
    if K <= 256 and N >= 4096 and M <= 2:
        # short-K wide shapes (Qwen4 HC up 8192x256, int8): cold-weight sweep
        # (~/qwen4-fl/t4/opt/sweep_hci8.txt) M=1 18.0 -> 13.2 us, M=2 16.0 -> 14.4 us; bit-identical
        return dict(BLOCK_M=block_m, BLOCK_N=8, BLOCK_K=min(block_k, 256 if M == 1 else 128), num_warps=1)
    if M == 2 and os.environ.get("FLAGGEMS_W8A8_GEMV_M2_LEGACY") != "1":
        # gfx1151 cold-weight sweep (~/qwen4-fl/t4/opt/sweep_gemv_m2.txt): keeping the whole-row
        # K tile at M=2 streams weights at the M=1 rate (2048x4096 79.9 -> 40.2 us,
        # 4096x2048 54.4 -> 40.1, 8192x2048 95.7 -> 79.1, 1024x2048 20.8 -> 13.5; bit-identical).
        if K >= 4096:
            block_n, warps = 2, 8
        elif K <= 512:
            block_n, warps = 4, 1
        elif N >= 8192:
            block_n, warps = 4, 4
        else:
            block_n, warps = 2, 4
        return dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps)
    if block_m > 1:
        # register tile is BLOCK_M x BLOCK_N x BLOCK_K int32
        block_k = min(block_k, 2048 // block_m)
    return dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=warps)


def _pick_gemm(M, N, K, device):
    if M >= 2048 and _arch(device).startswith("gfx11"):
        # gfx1151 sweep at M=16384 (Qwen4 dense W8A8 shapes): 1.13-1.33x over
        # 128x256x64/8 warps, ~35 TOPS on the 2048-4096-wide shapes.
        if K <= 512:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=4)
        if N <= 128:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=8)
        return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, num_warps=4)
    if M >= 128 and _arch(device).startswith("gfx11"):
        # gfx1151 sweeps at M=256 and 1024: 1.2-2.0x over the generic tiles (bit-identical).
        if K <= 512:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=4)
        if N <= 128:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=8)
        return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=4)
    if M >= 512:
        cfg = dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8)
    elif M >= 128:
        cfg = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_warps=4)
    else:
        cfg = dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=128, GROUP_M=8, num_warps=4)
    return cfg


GEMV_MAX_M = 4


def w8a8_scaled_mm(x_q, w_q, s_x, s_w, bias=None, out_dtype=torch.bfloat16, config=None):
    """y[M, N] = (x_q[M, K] @ w_q[N, K].T) * s_x[M, None] * s_w[None, N] (+ bias)."""
    logger.debug("GEMS W8A8_SCALED_MM")
    assert x_q.dtype == torch.int8 and w_q.dtype == torch.int8
    assert x_q.dim() == 2 and x_q.stride(1) == 1 and w_q.stride(1) == 1
    M, K = x_q.shape
    N = w_q.shape[0]
    assert w_q.shape[1] == K, (x_q.shape, w_q.shape)
    s_x = s_x.reshape(-1)
    s_w = s_w.reshape(-1)
    assert s_x.dtype == torch.float32 and s_w.dtype == torch.float32
    assert s_x.numel() == M and s_w.numel() == N
    y = torch.empty((M, N), dtype=out_dtype, device=x_q.device)
    if M == 0:
        return y
    b = bias if bias is not None else s_w
    with torch.cuda.device(x_q.device):
        if M <= GEMV_MAX_M and (config is None or config.get("GEMV")):
            cfg = dict(config or _pick_gemv(M, N, K, x_q.device))
            cfg.pop("GEMV", None)
            warps = cfg.pop("num_warps")
            grid = (triton.cdiv(N, cfg["BLOCK_N"]),)
            _w8a8_gemv_kernel[grid](
                x_q, w_q, s_x, s_w, b, y, M, N, K,
                x_q.stride(0), w_q.stride(0), y.stride(0),
                HAS_BIAS=bias is not None, num_warps=warps, num_stages=1, **cfg)
        else:
            cfg = dict(config or _pick_gemm(M, N, K, x_q.device))
            warps = cfg.pop("num_warps")
            stages = cfg.pop("num_stages", 1)
            grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
            _w8a8_gemm_kernel[grid](
                x_q, w_q, s_x, s_w, b, y, M, N, K,
                x_q.stride(0), w_q.stride(0), y.stride(0),
                HAS_BIAS=bias is not None, EVEN_K=K % cfg["BLOCK_K"] == 0,
                num_warps=warps, num_stages=stages, **cfg)
    return y


@triton.jit
def _w8a8_gemv_fq_kernel(
    x_ptr, w_ptr, sw_ptr, b_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn, stride_ym,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Small-M W8A8 GEMV with the dynamic per-token int8 activation quant fused in.

    Same arithmetic as dynamic_per_token_quant_int8 (scale = absmax/127,
    q = clamp(nearbyint(x * 127/absmax))) followed by _w8a8_gemv_kernel, so the
    result is bit-identical; every program recomputes the (tiny) row absmax
    instead of launching a separate quant kernel and round-tripping x_q/s_x."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_rows = x_ptr + offs_m[:, None] * stride_xm
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        xf = tl.load(x_rows + k[None, :], mask=mask_m[:, None] & (k[None, :] < K), other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xf), axis=1))
    sx = amax / 127.0
    inv = tl.where(amax == 0.0, 0.0, 127.0 / amax)
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        xf = tl.load(x_rows + k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        xq = tl.clamp(tldevice.nearbyint(xf * inv[:, None]), -128.0, 127.0).to(tl.int8).to(tl.int32)
        acc += tl.sum(xq[:, None, :] * w[None, :, :], axis=2)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
    y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
    if HAS_BIAS:
        y += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
             y.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def w8a8_dynamic_gemv(x, w_q, s_w, bias=None, out_dtype=None, config=None):
    """y = W8A8 linear with dynamic per-token int8 quant of x fused in (M <= GEMV_MAX_M)."""
    logger.debug("GEMS W8A8_DYNAMIC_GEMV")
    assert x.dim() == 2 and x.stride(1) == 1 and w_q.dtype == torch.int8 and w_q.stride(1) == 1
    M, K = x.shape
    N = w_q.shape[0]
    assert w_q.shape[1] == K and M <= GEMV_MAX_M
    s_w = s_w.reshape(-1)
    y = torch.empty((M, N), dtype=out_dtype or x.dtype, device=x.device)
    if M == 0:
        return y
    cfg = dict(config or _pick_gemv(M, N, K, x.device))
    cfg.pop("GEMV", None)
    warps = cfg.pop("num_warps")
    b = bias if bias is not None else s_w
    with torch.cuda.device(x.device):
        _w8a8_gemv_fq_kernel[(triton.cdiv(N, cfg["BLOCK_N"]),)](
            x, w_q, s_w, b, y, M, N, K, x.stride(0), w_q.stride(0), y.stride(0),
            HAS_BIAS=bias is not None, num_warps=warps, num_stages=1, **cfg)
    return y
