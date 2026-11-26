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

"""Decode-time (few tokens) grouped W8A8 INT8 MoE expert GEMM.

Drop-in for ``invoke_fused_moe_triton_kernel`` with ``use_int8_w8a8`` and
per-channel weight scales when only a handful of (token, expert) pairs exist.
The tiled kernel spends a 16-row ``tl.dot`` tile on one valid row; this one
streams each selected expert row once and accumulates exact int32.

* ``A``  int8 ``[M, K]`` with ``A_scale`` fp32 ``[M, 1]`` (dynamic per token)
* ``B``  int8 ``[E, N, K]`` (K contiguous), ``B_scale`` fp32 ``[E, N, 1]``
* ``C``  ``[M * top_k, N]`` rows indexed by (token, expert) pair

Both vLLM routing modes are handled: aligned blocks (``sorted_token_ids``)
and the naive one-pair-per-block assignment (``sorted_token_ids is None``).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _row_dot(a_row, w_base, mask_n, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        w = tl.load(w_base + k[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        x = tl.load(a_row + k).to(tl.int32)
        acc += tl.sum(w * x[None, :], axis=1)
    return acc


@triton.jit
def _moe_w8a8_gemv_kernel(
    a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, tw_ptr,
    sorted_ptr, expert_ids_ptr, ntpp_ptr,
    N, K, num_valid,
    stride_am, stride_be, stride_bn, stride_cm, stride_bse, stride_bsn,
    top_k: tl.constexpr,
    NAIVE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    blk = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if NAIVE:
        n_rows = 1
    else:
        n_rows = BLOCK_SIZE_M
        if blk * BLOCK_SIZE_M >= tl.load(ntpp_ptr):
            return
    expert = tl.load(expert_ids_ptr + blk).to(tl.int64)
    for r in range(n_rows):
        if NAIVE:
            tok = blk
        else:
            tok = tl.load(sorted_ptr + blk * BLOCK_SIZE_M + r)
        if tok < num_valid:
            c_row = c_ptr + tok.to(tl.int64) * stride_cm + offs_n
            if expert < 0:
                # expert not on this rank (EP): zero rows, like write_zeros_to_output
                tl.store(c_row, tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty), mask=mask_n)
            else:
                arow = (tok // top_k).to(tl.int64)
                acc = _row_dot(a_ptr + arow * stride_am,
                               b_ptr + expert * stride_be + offs_n[:, None].to(tl.int64) * stride_bn,
                               mask_n, K, BLOCK_N, BLOCK_K)
                ws = tl.load(bs_ptr + expert * stride_bse + offs_n * stride_bsn, mask=mask_n, other=0.0)
                y = acc.to(tl.float32) * tl.load(as_ptr + arow) * ws
                if MUL_ROUTED_WEIGHT:
                    y = y * tl.load(tw_ptr + tok).to(tl.float32)
                tl.store(c_row, y.to(c_ptr.dtype.element_ty), mask=mask_n)


def _pow2_divisor(n, cap):
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _pick(N, K):
    """gfx1151 sweep (M=1, top-8, ~/w8a8-395/sweep_dec.txt): whole rows.
    w13 1024x2048 124 -> 75 us (225 GB/s); w2 2048x512 34 us (247 GB/s)."""
    if K >= 1024:
        return 2, _pow2_divisor(K, 2048), 4
    return 16, _pow2_divisor(K, 2048), 4


def invoke_fused_moe_w8a8_gemv(
    A, B, C, A_scale, B_scale, topk_weights, sorted_token_ids, expert_ids,
    num_tokens_post_padded, mul_routed_weight, top_k, block_size_m, config=None,
):
    """Same contract as invoke_fused_moe_triton_kernel (int8 w8a8, per-channel)."""
    logger.debug("GEMS MOE W8A8 GEMV")
    assert A.dtype == torch.int8 and B.dtype == torch.int8
    M, K = A.shape
    E, N, KB = B.shape
    assert KB == K and A.stride(1) == 1 and B.stride(2) == 1
    assert A_scale is not None and A_scale.numel() == M
    assert B_scale.dim() == 3 and B_scale.size(2) == 1
    num_valid = M * top_k
    naive = sorted_token_ids is None
    if naive:
        n_blocks = num_valid
    else:
        em = min(sorted_token_ids.numel(), num_valid * block_size_m)
        n_blocks = triton.cdiv(em, block_size_m)
    block_n, block_k, warps = (config["BLOCK_N"], config["BLOCK_K"], config["num_warps"]) if config else _pick(N, K)
    assert K % block_k == 0
    c2 = C.view(-1, N)
    grid = (n_blocks, triton.cdiv(N, block_n))
    with torch.cuda.device(A.device):
        _moe_w8a8_gemv_kernel[grid](
            A, B, c2, A_scale.reshape(-1), B_scale,
            topk_weights if topk_weights is not None else A_scale,
            sorted_token_ids if sorted_token_ids is not None else expert_ids,
            expert_ids, num_tokens_post_padded,
            N, K, num_valid,
            A.stride(0), B.stride(0), B.stride(1), c2.stride(0),
            B_scale.stride(0), B_scale.stride(1),
            top_k=top_k, NAIVE=naive, BLOCK_SIZE_M=block_size_m,
            BLOCK_N=block_n, BLOCK_K=block_k,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            num_warps=warps, num_stages=1,
        )
