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

"""Decode-time (few tokens) grouped W4A16 MoE expert GEMM.

Drop-in for ``invoke_fused_moe_wna16_triton_kernel`` when only a handful of
(token, expert) pairs exist.  The tiled ``fused_moe_kernel_gptq_awq`` spends a
16-row ``tl.dot`` tile on a single valid row and re-reads every packed byte
twice; this kernel walks the aligned blocks, skips padding rows with a scalar
branch and streams each expert row once (int32 words, whole K).

Weights: ``B`` uint8 ``[E, N, K // 2]`` (two int4 per byte, low nibble first,
i.e. the compressed-tensors int32 ``[E, N, K // 8]`` words viewed as bytes),
``B_scale`` ``[E, N, K // G]``; symmetric ``uint4b8``.
"""

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.fused.w4a16_gemm import (
    _dequant_tile,
    _wide_gpu,
    _dot_words,
    _load_tile_scales,
    _x8_columns,
)

logger = logging.getLogger(__name__)


@triton.jit
def _moe_w4a16_gemv_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
    tw_ptr,
    sorted_ptr,
    expert_ids_ptr,
    ntpp_ptr,
    N,
    K,
    num_valid,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    stride_se,
    stride_sn,
    top_k: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KW: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    blk = tl.program_id(0)
    pid_n = tl.program_id(1)
    if blk * BLOCK_SIZE_M >= tl.load(ntpp_ptr):
        return
    expert = tl.load(expert_ids_ptr + blk).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if expert < 0:
        # expert not on this rank (EP): its rows must read as zero in the
        # top-k sum, same as vLLM's write_zeros_to_output
        for r in range(BLOCK_SIZE_M):
            tok = tl.load(sorted_ptr + blk * BLOCK_SIZE_M + r)
            if tok < num_valid:
                tl.store(c_ptr + tok.to(tl.int64) * stride_cm + offs_n,
                         tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty), mask=mask_n)
        return
    offs_w = tl.arange(0, BLOCK_KW)
    KW = K // 8
    WPG: tl.constexpr = GROUP // 8
    w_base = b_ptr + expert * stride_be + offs_n[:, None] * stride_bn
    s_base = s_ptr + expert * stride_se + offs_n[:, None] * stride_sn
    for r in range(BLOCK_SIZE_M):
        tok = tl.load(sorted_ptr + blk * BLOCK_SIZE_M + r)
        if tok < num_valid:
            a_row = a_ptr + (tok // top_k).to(tl.int64) * stride_am
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for kw0 in range(0, KW, BLOCK_KW):
                kw = kw0 + offs_w
                wq = tl.load(w_base + kw[None, :], mask=mask_n[:, None], other=0)
                s = tl.load(s_base + (kw // WPG)[None, :], mask=mask_n[:, None],
                            other=0.0).to(tl.float32)
                x0, x1, x2, x3, x4, x5, x6, x7 = _x8_columns(a_row, kw, BLOCK_KW)
                part = _dot_words(wq, x0, x1, x2, x3, x4, x5, x6, x7)
                acc += tl.sum(part * s, axis=1)
            if MUL_ROUTED_WEIGHT:
                acc = acc * tl.load(tw_ptr + tok).to(tl.float32)
            tl.store(c_ptr + tok.to(tl.int64) * stride_cm + offs_n,
                     acc.to(c_ptr.dtype.element_ty), mask=mask_n)


def _pow2_divisor(n, cap):
    """Largest power of two <= cap that divides n (the K loops have no mask,
    so the word tile must divide K // 8 exactly)."""
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _pick(N, K, group=None, device=None):
    """gfx1150 sweep (GPU time, M=1, top-8): long rows -> 8 rows x whole K,
    1 warp (w13 2048: 64 GB/s); short rows (K<=512) -> 64 rows x 32 words,
    2 warps (w2 512: 46 -> 69 GB/s).

    gfx1151 (CUDA-graph replay, 1 token x top-8, rotating expert sets, paired
    vs the table above; Qwen4 E=256 2048/512): short rows -> 32 rows x 32
    words, 1 warp (-11% g32, -11% g128); long rows with g32 scales -> 4 warps
    (-9%; g128 keeps 1 warp, already ~198 GB/s).
    FLAGGEMS_MOE_W4_GEMV_LEGACY=1 keeps the gfx1150 table (A/B reference).
    """
    KW = K // 8
    wide = (device is not None and _wide_gpu(device)
            and os.environ.get("FLAGGEMS_MOE_W4_GEMV_LEGACY") != "1")
    if KW <= 64:
        if wide:
            return 32, _pow2_divisor(KW, 32), 1
        return 64, _pow2_divisor(KW, 32), 2
    if wide and group is not None and group <= 32:
        return 8, _pow2_divisor(KW, 256), 4
    return 8, _pow2_divisor(KW, 256), 1


def invoke_fused_moe_wna16_gemv(
    A, B, C, B_scale, topk_weights, sorted_token_ids, expert_ids,
    num_tokens_post_padded, mul_routed_weight, top_k, block_size_m, group_size,
):
    """Same contract as invoke_fused_moe_wna16_triton_kernel (int4, no zp)."""
    logger.debug("GEMS MOE W4A16 GEMV")
    M = A.size(0)
    num_valid = M * top_k  # == topk_ids.numel() for this launch
    E, N, K2 = B.shape
    K = K2 * 2
    # the kernel reads x rows as contiguous 8-element runs (_x8_columns)
    assert A.size(1) == K and A.stride(1) == 1 and B.stride(2) == 1
    assert K % 8 == 0 and K % group_size == 0
    b32 = B.view(torch.int32) if B.dtype == torch.uint8 else B
    em = min(sorted_token_ids.numel(), num_valid * block_size_m)
    n_blocks = triton.cdiv(em, block_size_m)
    block_n, block_kw, warps = _pick(N, K, group_size, A.device)
    c2 = C.view(-1, N)
    grid = (n_blocks, triton.cdiv(N, block_n))
    with torch.cuda.device(A.device):
        _moe_w4a16_gemv_kernel[grid](
            A, b32, c2, B_scale,
            topk_weights if topk_weights is not None else A,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, num_valid,
            A.stride(0), b32.stride(0), b32.stride(1), c2.stride(0),
            B_scale.stride(0), B_scale.stride(1),
            top_k=top_k, GROUP=group_size, BLOCK_SIZE_M=block_size_m,
            BLOCK_N=block_n, BLOCK_KW=block_kw,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            num_warps=warps, num_stages=1,
        )


@triton.jit
def _moe_w4a16_tiled_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    s_ptr,
    tw_ptr,
    sorted_ptr,
    expert_ids_ptr,
    ntpp_ptr,
    N,
    K,
    EM,
    num_valid,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    stride_se,
    stride_sn,
    top_k: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    FAST_DEQ: tl.constexpr = False,
):
    """Prefill-time grouped W4A16 MoE GEMM: each packed int32 / scale is read
    once per tile and unpacked with a reshape (no per-nibble byte re-reads)."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m * BLOCK_SIZE_M >= tl.load(ntpp_ptr):
        return
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    tok = tl.load(sorted_ptr + offs_m)
    tmask = tok < num_valid
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < N
    if expert < 0:
        # expert not on this rank (EP): write zeros like vLLM's kernel
        tl.store(c_ptr + tok.to(tl.int64)[:, None] * stride_cm + offs_n[None, :],
                 tl.zeros((BLOCK_SIZE_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
                 mask=tmask[:, None] & nmask[None, :])
        return
    BKW: tl.constexpr = BLOCK_K // 8
    offs_k = tl.arange(0, BLOCK_K)
    offs_w = tl.arange(0, BKW)
    offs_i = tl.arange(0, 8)
    a_rows = a_ptr + (tok // top_k).to(tl.int64)[:, None] * stride_am
    w_rows = b_ptr + expert * stride_be + offs_n[:, None] * stride_bn
    s_rows = s_ptr + expert * stride_se + offs_n[:, None] * stride_sn
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_rows + k0 + offs_k[None, :], mask=tmask[:, None], other=0.0)
        wq = tl.load(w_rows + (k0 // 8 + offs_w)[None, :], mask=nmask[:, None], other=0)
        s = _load_tile_scales(s_rows, k0, nmask, GROUP, BLOCK_K)
        q = (wq[:, :, None] >> (offs_i * 4)[None, None, :]) & 0xF
        w = _dequant_tile(q, s, a.dtype, GROUP, BLOCK_N, BLOCK_K, FAST_DEQ)
        acc += tl.dot(a, tl.trans(w))
    if MUL_ROUTED_WEIGHT:
        rw = tl.load(tw_ptr + tok, mask=tmask, other=0.0).to(tl.float32)
        acc = acc * rw[:, None]
    tl.store(c_ptr + tok.to(tl.int64)[:, None] * stride_cm + offs_n[None, :],
             acc.to(c_ptr.dtype.element_ty), mask=tmask[:, None] & nmask[None, :])


def invoke_fused_moe_wna16_tiled_v2(
    A, B, C, B_scale, topk_weights, sorted_token_ids, expert_ids,
    num_tokens_post_padded, mul_routed_weight, top_k, block_size_m, group_size,
    config=None,
):
    logger.debug("GEMS MOE W4A16 TILED V2")
    M = A.size(0)
    num_valid = M * top_k
    E, N, K2 = B.shape
    K = K2 * 2
    b32 = B.view(torch.int32) if B.dtype == torch.uint8 else B
    em = sorted_token_ids.numel()
    if M < block_size_m:
        em = min(em, num_valid * block_size_m)
    cfg = dict(config or {})
    block_n = cfg.get("BLOCK_N", 64)
    block_k = cfg.get("BLOCK_K", 32 if K % 64 else 64)
    warps = cfg.get("num_warps", 4)
    stages = cfg.get("num_stages", 1)
    # no K mask in the kernel: K must tile exactly (and groups must too)
    assert A.stride(1) == 1 and K % block_k == 0 and K % group_size == 0, (K, block_k)
    c2 = C.view(-1, N)
    grid = (triton.cdiv(em, block_size_m) * triton.cdiv(N, block_n),)
    with torch.cuda.device(A.device):
        _moe_w4a16_tiled_kernel[grid](
            A, b32, c2, B_scale,
            topk_weights if topk_weights is not None else A,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, em, num_valid,
            A.stride(0), b32.stride(0), b32.stride(1), c2.stride(0),
            B_scale.stride(0), B_scale.stride(1),
            top_k=top_k, GROUP=group_size, BLOCK_SIZE_M=block_size_m,
            BLOCK_N=block_n, BLOCK_K=block_k,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            FAST_DEQ=cfg.get("FAST_DEQ", False),
            num_warps=warps, num_stages=stages,
        )
