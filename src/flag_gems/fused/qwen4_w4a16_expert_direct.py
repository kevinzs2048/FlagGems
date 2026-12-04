# SPDX-License-Identifier: Apache-2.0
"""Direct reduction for symmetric group-32 W4A16 routed experts on Iluvatar."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expert_direct(
    X, W, Scales, Routes, Weights, Y, K: tl.constexpr, N: tl.constexpr,
    INPUT_ROUTES: tl.constexpr, WEIGHTED: tl.constexpr,
    WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
    SE: tl.constexpr, SN: tl.constexpr, SK: tl.constexpr,
    BN: tl.constexpr, BYTES: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(Routes + route).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, BYTES)
    acc = tl.full((BN, BYTES), 0, tl.float32)
    for tile in range(K // (BYTES * 2)):
        k = tile * BYTES + lanes
        packed = tl.load(W + expert * WE + n[:, None] * WN + k[None, :] * WK)
        scale = tl.load(Scales + expert * SE + n[:, None] * SN + (k[None, :] // 16) * SK).to(tl.float32)
        lo = ((packed & 15).to(tl.float32) - 8) * scale
        hi = ((packed >> 4).to(tl.float32) - 8) * scale
        # Keep the dequantization rounding used by the BF16 matrix implementation.
        lo = lo.to(tl.bfloat16).to(tl.float32)
        hi = hi.to(tl.bfloat16).to(tl.float32)
        x_base = X + (route // INPUT_ROUTES) * K + k * 2
        a = tl.load(x_base).to(tl.float32)
        b = tl.load(x_base + 1).to(tl.float32)
        acc = tl.fma(lo, a[None, :], acc)
        acc = tl.fma(hi, b[None, :], acc)
    result = tl.sum(acc, axis=1)
    if WEIGHTED:
        result *= tl.load(Weights + route)
    tl.store(Y + route * N + n, result.to(tl.bfloat16))


def qwen4_expert_direct(x, w, out, scales, ids, weights, routes_per_input, weighted, bn, nbytes, warps):
    k, n = x.shape[-1], w.shape[1]
    if not (
        ids.ndim == 2 and ids.shape == weights.shape and ids.shape[1] == 8
        and 1 <= ids.shape[0] <= 4 and routes_per_input in (1, 8)
        and x.shape == (ids.numel() // routes_per_input, k)
        and w.ndim == 3 and w.shape[-1] * 2 == k and scales.shape == (w.shape[0], n, k // 32)
        and x.dtype == out.dtype == scales.dtype == torch.bfloat16 and w.dtype == torch.uint8
        and ids.dtype in (torch.int32, torch.int64) and out.numel() == ids.numel() * n
        and x.is_contiguous() and ids.is_contiguous() and weights.is_contiguous() and out.is_contiguous()
        and x.device == w.device == out.device == scales.device == ids.device == weights.device
        and k % (2 * nbytes) == 0 and n % bn == 0
    ):
        raise ValueError("Unsupported group-32 routed expert layout")
    _expert_direct[(ids.numel(), n // bn)](
        x, w, scales, ids, weights, out, k, n, routes_per_input, weighted,
        *w.stride(), *scales.stride(), bn, nbytes, num_warps=warps, num_stages=1,
    )
