# SPDX-License-Identifier: Apache-2.0
"""Compute two BF16 query rows together against a shared dense weight tile on MR-V100."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qwen4_pair_linear(X, W, Y, N: tl.constexpr, K: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc0 = tl.full((BN, BK), 0, tl.float32)
    acc1 = tl.full((BN, BK), 0, tl.float32)
    for tile in range(K // BK):
        col = tile * BK + k
        w = tl.load(W + n[:, None] * K + col[None, :]).to(tl.float32)
        x0 = tl.load(X + col).to(tl.float32)
        x1 = tl.load(X + K + col).to(tl.float32)
        acc0 = tl.fma(w, x0[None, :], acc0)
        acc1 = tl.fma(w, x1[None, :], acc1)
    tl.store(Y + n, tl.sum(acc0, 1).to(tl.bfloat16))
    tl.store(Y + N + n, tl.sum(acc1, 1).to(tl.bfloat16))


def qwen4_pair_linear(x, weight, block_n, block_k, num_warps):
    n, k = weight.shape
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    _qwen4_pair_linear[(n // block_n,)](
        x, weight, out, n, k, block_n, block_k, num_warps=num_warps, num_stages=1,
    )
    return out
