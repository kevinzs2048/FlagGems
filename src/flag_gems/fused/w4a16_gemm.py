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

"""Grouped W4A16 GEMM: y = x @ dequant(w).T

Weights stay in the compressed-tensors "pack-quantized" checkpoint layout, so
no repacking is needed at load time:

* ``w_q``     int32 ``[N, K // 8]``  -- 8 int4 values per word along K,
                                       low nibble first (``k = 8 * j + i``)
* ``w_s``     fp16/bf16 ``[N, K // G]`` -- one scale per group of ``G`` along K
* encoding    ``uint4b8`` (symmetric): ``w = (q - 8) * s``

One tiled kernel serves decode and prefill: the int4 tile is unpacked,
scaled to the activation dtype and fed to ``tl.dot`` (WMMA on RDNA, MFMA on
CDNA).  Small-N shapes split K across programs; partials are reduced in fp32.
"""

import functools
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _load_tile_scales(s_rows, k0, mask_n, GROUP: tl.constexpr, BLOCK_K: tl.constexpr):
    """Scales of the K tile starting at ``k0`` (a multiple of BLOCK_K).

    BLOCK_K and GROUP are powers of two, so a tile either spans whole groups
    (GROUP <= BLOCK_K: [BN, BLOCK_K // GROUP], the original code path) or sits
    strictly inside one group (GROUP > BLOCK_K, e.g. G128 with the 32/64-deep prefill tiles: [BN, 1]).
    Issued before the nibble unpack (as the original inline load was) so it
    overlaps with the weight load; issuing it after costs 11-17% at M=1024.
    """
    if GROUP > BLOCK_K:
        return tl.load(s_rows + k0 // GROUP, mask=mask_n[:, None], other=0.0)
    else:
        BKG: tl.constexpr = BLOCK_K // GROUP
        return tl.load(s_rows + (k0 // GROUP + tl.arange(0, BKG))[None, :],
                       mask=mask_n[:, None], other=0.0)


@triton.jit
def _dequant_tile(q, s, dtype: tl.constexpr, GROUP: tl.constexpr,
                  BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, FAST_DEQ: tl.constexpr):
    """[BLOCK_N, BLOCK_K/8, 8] nibbles + _load_tile_scales -> [BLOCK_N, BLOCK_K]."""
    if FAST_DEQ:
        # int4 -> bf16/fp16 by OR-ing the nibble into the mantissa of a
        # power-of-two constant (bf16 0x4300 = 128, fp16 0x6400 = 1024):
        # gives MAGIC + q exactly, no int->float conversion and no fp32.
        if dtype == tl.bfloat16:
            qf = (q | 0x4300).to(tl.int16).to(tl.bfloat16, bitcast=True) - 136.0
        else:
            qf = (q | 0x6400).to(tl.int16).to(tl.float16, bitcast=True) - 1032.0
        qf = qf.to(dtype)
    else:
        qf = (q - 8).to(tl.float32)
    if GROUP > BLOCK_K:
        if FAST_DEQ:
            w = tl.reshape(qf, (BLOCK_N, BLOCK_K)) * s.to(dtype)
        else:
            w = (tl.reshape(qf, (BLOCK_N, BLOCK_K)) * s.to(tl.float32)).to(dtype)
    else:
        BKG: tl.constexpr = BLOCK_K // GROUP
        qf = tl.reshape(qf, (BLOCK_N, BKG, GROUP))
        if FAST_DEQ:
            w = tl.reshape(qf * s.to(dtype)[:, :, None], (BLOCK_N, BLOCK_K))
        else:
            w = tl.reshape(qf * s.to(tl.float32)[:, :, None], (BLOCK_N, BLOCK_K)).to(dtype)
    return w


@triton.jit
def _w4a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ys,
    stride_ym,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    FAST_DEQ: tl.constexpr = False,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # grouped ordering for L2 reuse of the weight tiles across M blocks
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

    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split

    BKW: tl.constexpr = BLOCK_K // 8
    offs_w = tl.arange(0, BKW)
    offs_i = tl.arange(0, 8)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        k = k_start + k0 + offs_k
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        # each packed word / scale is loaded exactly once
        wq = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + ((k_start + k0) // 8 + offs_w)[None, :],
            mask=mask_n[:, None],
            other=0,
        )
        s = _load_tile_scales(s_ptr + offs_n[:, None] * stride_sn, k_start + k0, mask_n,
                              GROUP, BLOCK_K)
        q = (wq[:, :, None] >> (offs_i * 4)[None, None, :]) & 0xF  # [BN, BKW, 8]
        w = _dequant_tile(q, s, x.dtype, GROUP, BLOCK_N, BLOCK_K, FAST_DEQ)
        acc += tl.dot(x, tl.trans(w))

    y_ptrs = y_ptr + pid_k * stride_ys + offs_m[:, None] * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w4a16_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ys,
    stride_ym,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KW: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Small-M path: no tensor cores, one packed word loaded once, long
    contiguous K runs per weight row (bandwidth bound)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_KW)
    mask_m = offs_m < M
    mask_n = offs_n < N
    KW = K // 8
    kw_per_split = KW // SPLIT_K
    kw_start = pid_k * kw_per_split
    WPG: tl.constexpr = GROUP // 8
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kw0 in range(0, kw_per_split, BLOCK_KW):
        kw = kw_start + kw0 + offs_w
        wq = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + kw[None, :],
            mask=mask_n[:, None],
            other=0,
        )
        s = tl.load(
            s_ptr + offs_n[:, None] * stride_sn + (kw // WPG)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        part = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_KW), dtype=tl.float32)
        for i in tl.static_range(8):
            q = ((wq >> (4 * i)) & 0xF).to(tl.float32) - 8.0
            xi = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (kw * 8 + i)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            part += q[None, :, :] * xi[:, None, :]
        acc += tl.sum(part * s[None, :, :], axis=2)
    y_ptrs = y_ptr + pid_k * stride_ys + offs_m[:, None] * stride_ym + offs_n[None, :]
    tl.store(
        y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :]
    )


@triton.jit
def _x8_columns(x_ptr, kw, BLOCK_KW: tl.constexpr):
    """Load x[kw*8 : kw*8+8] for every word contiguously and split it into the
    8 nibble-aligned column vectors (avoids 8 stride-8 gathers)."""
    offs_i = tl.arange(0, 8)
    x8 = tl.load(x_ptr + (kw * 8)[:, None] + offs_i[None, :]).to(tl.float32)
    e, o = tl.split(tl.reshape(x8, (BLOCK_KW, 4, 2)))
    e04, e26 = tl.split(tl.reshape(e, (BLOCK_KW, 2, 2)))
    o15, o37 = tl.split(tl.reshape(o, (BLOCK_KW, 2, 2)))
    x0, x4 = tl.split(e04)
    x2, x6 = tl.split(e26)
    x1, x5 = tl.split(o15)
    x3, x7 = tl.split(o37)
    return x0, x1, x2, x3, x4, x5, x6, x7


@triton.jit
def _dot_words(wq, x0, x1, x2, x3, x4, x5, x6, x7):
    part = (((wq >> 0) & 0xF).to(tl.float32) - 8.0) * x0[None, :]
    part += (((wq >> 4) & 0xF).to(tl.float32) - 8.0) * x1[None, :]
    part += (((wq >> 8) & 0xF).to(tl.float32) - 8.0) * x2[None, :]
    part += (((wq >> 12) & 0xF).to(tl.float32) - 8.0) * x3[None, :]
    part += (((wq >> 16) & 0xF).to(tl.float32) - 8.0) * x4[None, :]
    part += (((wq >> 20) & 0xF).to(tl.float32) - 8.0) * x5[None, :]
    part += (((wq >> 24) & 0xF).to(tl.float32) - 8.0) * x6[None, :]
    part += (((wq >> 28) & 0xF).to(tl.float32) - 8.0) * x7[None, :]
    return part


@triton.jit
def _w4a16_gemv1_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    N,
    K,
    stride_wn,
    stride_sn,
    stride_ys,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KW: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """M == 1: contiguous x loads (80 GB/s on 12288x2048 vs 74 for the
    gather variant on gfx1150)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_KW)
    mask_n = offs_n < N
    kw_per_split = (K // 8) // SPLIT_K
    kw_start = pid_k * kw_per_split
    WPG: tl.constexpr = GROUP // 8
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kw0 in range(0, kw_per_split, BLOCK_KW):
        kw = kw_start + kw0 + offs_w
        wq = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + kw[None, :],
            mask=mask_n[:, None],
            other=0,
        )
        s = tl.load(
            s_ptr + offs_n[:, None] * stride_sn + (kw // WPG)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        x0, x1, x2, x3, x4, x5, x6, x7 = _x8_columns(x_ptr, kw, BLOCK_KW)
        part = _dot_words(wq, x0, x1, x2, x3, x4, x5, x6, x7)
        acc += tl.sum(part * s, axis=1)
    tl.store(y_ptr + pid_k * stride_ys + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)


@functools.lru_cache(maxsize=None)
def _wide_gpu(device) -> bool:
    """Big RDNA3.5 iGPUs (Radeon 8060S / gfx1151: 20 WGPs reported) want a
    different decode-GEMV / prefill-GEMM table than the 890M (gfx1150: 8 WGPs).

    The tables were swept on gfx1151 only, so the gate is the architecture,
    not the unit count: CDNA (gfx9xx) and NVIDIA keep the default tables.
    Any query failure answers False (default tables), same as ``linear``.
    """
    try:
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", "") or ""
        return arch.split(":")[0] == "gfx1151"
    except Exception:
        return False


def _pick_gemv1_config(N, K, device=None):
    KW = K // 8
    if device is not None and _wide_gpu(device):
        # gfx1151 sweep (runs/m5_sweep.py, HIP-graph GPU time, MALL-cold):
        # one program reads whole rows (<= 512 words = 2 KB).
        #   8192x2048 51.3 -> 45.1 us (210 GB/s), 2048x4096 39.8 -> 24.0 us,
        #   512x2048 7.5 -> 5.1 us, 2048x512 5.9 -> 4.7 us.
        block_kw = min(512, KW)
        while KW % block_kw:
            block_kw //= 2
        if N >= 4096:
            return dict(BLOCK_N=8, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=4)
        if K >= 4096:
            return dict(BLOCK_N=4, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=4)
        if K >= 1024:
            return dict(BLOCK_N=1, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=1)
        return dict(BLOCK_N=2, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=1)
    block_kw = min(256, KW)
    while KW % block_kw:
        block_kw //= 2
    if N >= 4096:
        return dict(BLOCK_N=8, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=2)
    if K >= 4096:
        return dict(BLOCK_N=4, BLOCK_KW=block_kw, SPLIT_K=1, num_warps=4)
    return dict(BLOCK_N=4, BLOCK_KW=min(128, block_kw), SPLIT_K=1, num_warps=1)


def _pick_gemv_config(M, N, K):
    """Sweep-derived (gfx1150, M=1): read whole rows (<=256 words = 1 KB),
    narrow N tiles; split K only for small-N/large-K shapes."""
    KW = K // 8
    block_m = triton.next_power_of_2(M)
    if block_m == 2 and N < 4096 and os.environ.get("FLAGGEMS_W4A16_M2_LEGACY") != "1":
        # gfx1151 cold-weight sweep at M=2, g32 (~/qwen4-fl/t4/opt/sweep_w4_dec.txt):
        # 1024x2048 16.3 -> 12.1 us (no split-K), 2048x512 7.6 -> 5.0 us
        if K >= 1024:
            bkw = min(256, KW)
            while KW % bkw:
                bkw //= 2
            return dict(BLOCK_M=2, BLOCK_N=8, BLOCK_KW=bkw, SPLIT_K=1, num_warps=4, num_stages=1)
        bkw = min(64, KW)
        while KW % bkw:
            bkw //= 2
        return dict(BLOCK_M=2, BLOCK_N=4, BLOCK_KW=bkw, SPLIT_K=1, num_warps=1, num_stages=1)
    block_kw = min(256 if block_m == 1 else 128, KW)
    while KW % block_kw:
        block_kw //= 2
    if N >= 4096:
        block_n, warps = 8, 2
    elif K >= 4096:
        block_n, warps = 2, 1
    else:
        block_n, warps = 4, 2
    split_k = 2 if (KW // block_kw) % 2 == 0 and KW >= 512 and N < 4096 else 1
    return dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_KW=block_kw,
                SPLIT_K=split_k, num_warps=warps, num_stages=1)


def _pick_config(M, N, K, group, device):
    """Static heuristics tuned on gfx1150 (16 CUs, wave32, 64 KB LDS)."""
    if M <= 16:
        # gfx1150 sweep (M=8/16): 16x32x128, 2 warps ~29 GB/s on 12288x2048
        # (the previous 16x64x64/4 warps ran at 8-10 GB/s); small-N/large-K
        # shapes split K four ways.
        if N <= 2048 and K >= 4096 and (K // 4) % 64 == 0:
            return dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, SPLIT_K=4, GROUP_M=1,
                        num_warps=2, num_stages=1)
        block_k = 128 if K % 128 == 0 else group
        return dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=block_k, SPLIT_K=1, GROUP_M=1,
                    num_warps=2, num_stages=1)
    if M >= 512 and _wide_gpu(device):
        # Large-M refinements (Qwen4 W4A16 g128 dense shapes, paired sweep vs
        # the M=1024 table below, all bit-identical): 128x256x32 for big N/K
        # from 4096 rows (8K: 16-21 -> 21-22 TF), 64-row tiles for K<=512
        # (from ~1K rows, -11..-25%) and for N<=1024 (only >= 8192 rows; worse
        # at 3-4K). g32 (Qwen3.6) is 2% slower at 8K with these -> g128 only.
        # FLAGGEMS_W4A16_WIDE_LARGE_M=0 restores the M=1024 table.
        if group >= 128 and os.environ.get("FLAGGEMS_W4A16_WIDE_LARGE_M", "1") == "1":
            if K <= 512 and M >= 768 and N >= 128 and K % 32 == 0:
                return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, SPLIT_K=1, GROUP_M=8,
                            num_warps=4, num_stages=1, FAST_DEQ=True)
            if M >= 4096 and N >= 2048 and K >= 2048 and K % 32 == 0:
                return dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=32, SPLIT_K=1, GROUP_M=8,
                            num_warps=8, num_stages=1, FAST_DEQ=True)
            if M >= 8192 and N <= 1024 and N >= 64 and K % 64 == 0:
                return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1, GROUP_M=8,
                            num_warps=4, num_stages=1, FAST_DEQ=False)
        # g32 shared-expert shapes (Qwen4 test checkpoint, paired sweep, both
        # bit-identical to the table below): K<=512 -> 64x64x64/4w (-20% at
        # 1K, -15% at 8K); N<=1024 only from ~6K rows (-17% at 8K, no gain
        # at 1K). The big g32 shapes keep the table (Qwen3.6 lost 2% with the
        # g128 tiles above).
        if group < 128 and os.environ.get("FLAGGEMS_W4A16_WIDE_LARGE_M", "1") == "1":
            if K <= 512 and M >= 768 and K % 64 == 0:
                return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1, GROUP_M=8,
                            num_warps=4, num_stages=1, FAST_DEQ=True)
            if N <= 1024 and M >= 6144 and K % 64 == 0:
                return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1, GROUP_M=8,
                            num_warps=4, num_stages=1, FAST_DEQ=False)
        # gfx1151 sweep (runs/m5_gemm_sweep.py, M=1024): 8-warp 256-row tiles.
        #   8192x2048 17.9 -> 22.3 TF, 2048x4096 14.3 -> 21.1 TF,
        #   512x2048 12.3 -> 18.3 TF (128x64x64).
        if N >= 2048 and K % 32 == 0:
            return dict(BLOCK_M=256, BLOCK_N=128, BLOCK_K=32, SPLIT_K=1, GROUP_M=8,
                        num_warps=8, num_stages=1, FAST_DEQ=True)
        if K % 64 == 0:
            return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1, GROUP_M=8,
                        num_warps=8, num_stages=1, FAST_DEQ=False)
    if M <= 64:
        block_m, block_n, block_k = 32, 64, 64
    elif M < 512:
        block_m, block_n, block_k = 128, 32, 64
    else:
        block_m, block_n, block_k = 128, 128, 32
    if K % block_k:
        block_k = group
    # bit-trick int4->bf16 dequant pays off once the tile is compute-bound
    # (+9% at M=1024, -6..+5% at M=256 on gfx1150)
    return dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
                GROUP_M=8, num_warps=4, num_stages=1, FAST_DEQ=M >= 512)


def w4a16_gemm(x, w_q, w_s, group_size, bias=None, config=None):
    """y[M, N] = x[M, K] @ dequant(w_q, w_s)[N, K].T (+ bias)."""
    logger.debug("GEMS W4A16_GEMM")
    assert x.dim() == 2 and x.stride(1) == 1
    assert w_q.dtype == torch.int32 and w_q.stride(1) == 1
    M, K = x.shape
    N = w_q.shape[0]
    assert w_q.shape[1] * 8 == K, (w_q.shape, K)
    assert K % group_size == 0 and w_s.shape == (N, K // group_size)
    if config is None and M <= 4:
        return _w4a16_gemv(x, w_q, w_s, group_size, bias)
    cfg = dict(config) if config else _pick_config(M, N, K, group_size, x.device)
    split_k = cfg.pop("SPLIT_K")
    num_warps = cfg.pop("num_warps")
    num_stages = cfg.pop("num_stages")
    assert (K // split_k) % cfg["BLOCK_K"] == 0, (K, split_k, cfg)
    if split_k == 1:
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    else:
        y = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
    grid = (
        triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),
        split_k,
    )
    with torch.cuda.device(x.device):
        _w4a16_gemm_kernel[grid](
            x,
            w_q,
            w_s,
            y,
            M,
            N,
            K,
            x.stride(0),
            w_q.stride(0),
            w_s.stride(0),
            M * N if split_k > 1 else 0,
            N,
            GROUP=group_size,
            SPLIT_K=split_k,
            num_warps=num_warps,
            num_stages=num_stages,
            **cfg,
        )
    if split_k > 1:
        y = y.sum(0).to(x.dtype)
    if bias is not None:
        y = y + bias
    return y


def _w4a16_gemv(x, w_q, w_s, group_size, bias=None, config=None):
    M, K = x.shape
    N = w_q.shape[0]
    # v3 (contiguous x) wins on the large shapes; small ones keep the gather
    # kernel (e.g. 64x2048: 3.2 vs 12.3 us, 2048x512: 12.1 vs 20.6 us).
    if (
        M == 1
        and config is None
        and x.stride(1) == 1
        and (N >= 4096 or K >= 4096 or _wide_gpu(x.device))
    ):
        cfg = _pick_gemv1_config(N, K, x.device)
        y = torch.empty((1, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(N, cfg["BLOCK_N"]), 1)
        with torch.cuda.device(x.device):
            _w4a16_gemv1_kernel[grid](
                x, w_q, w_s, y, N, K, w_q.stride(0), w_s.stride(0), 0,
                GROUP=group_size, BLOCK_N=cfg["BLOCK_N"], BLOCK_KW=cfg["BLOCK_KW"],
                SPLIT_K=1, num_warps=cfg["num_warps"], num_stages=1,
            )
        if bias is not None:
            y = y + bias
        return y
    cfg = dict(config) if config else _pick_gemv_config(M, N, K)
    split_k = cfg.pop("SPLIT_K")
    num_warps = cfg.pop("num_warps")
    num_stages = cfg.pop("num_stages")
    if split_k == 1:
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    else:
        y = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(N, cfg["BLOCK_N"]), split_k)
    with torch.cuda.device(x.device):
        _w4a16_gemv_kernel[grid](
            x, w_q, w_s, y, M, N, K,
            x.stride(0), w_q.stride(0), w_s.stride(0),
            M * N if split_k > 1 else 0, N,
            GROUP=group_size, SPLIT_K=split_k,
            num_warps=num_warps, num_stages=num_stages, **cfg,
        )
    if split_k > 1:
        y = y.sum(0).to(x.dtype)
    if bias is not None:
        y = y + bias
    return y
