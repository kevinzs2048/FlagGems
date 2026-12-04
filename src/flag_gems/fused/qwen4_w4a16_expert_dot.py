# SPDX-License-Identifier: Apache-2.0
"""Small-batch Qwen4 group-32 expert projections using BF16 matrix accumulation."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qwen4_expert_dot(
    X, W, Scales, Routes, RoutingWeights, Y,
    K: tl.constexpr, N: tl.constexpr, ROUTES_PER_INPUT: tl.constexpr,
    WEIGHTED: tl.constexpr, W_EXPERT: tl.constexpr, W_ROW: tl.constexpr, W_K: tl.constexpr,
    S_EXPERT: tl.constexpr, S_ROW: tl.constexpr, S_K: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(Routes + route).to(tl.int64)
    row = tl.arange(0, 16)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for tile in range(K // BK):
        k = tile * BK + lane
        x = tl.load(X + (route // ROUTES_PER_INPUT) * K + k)
        a = tl.where(row[:, None] == 0, x[None, :], 0.0).to(tl.bfloat16)
        packed = tl.load(W + expert * W_EXPERT + n[None, :] * W_ROW + (k[:, None] // 2) * W_K)
        code = (packed >> ((k[:, None] % 2) * 4)) & 15
        scale = tl.load(Scales + expert * S_EXPERT + n[None, :] * S_ROW + (k[:, None] // 32) * S_K)
        b = ((code.to(tl.float32) - 8.0) * scale.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(a, b, acc=acc)
    if WEIGHTED:
        acc *= tl.load(RoutingWeights + route)
    # The first matrix row corresponds to the routed token.
    tl.store(Y + (route + row[:, None]) * N + n[None, :], acc.to(tl.bfloat16),
             mask=row[:, None] == 0)


def qwen4_expert_dot(x, w, out, scales, ids, weights, routes_per_input, weighted,
                     block_n, block_k, num_warps):
    n, k = w.shape[1], x.shape[-1]
    if ids.ndim != 2 or ids.shape[1] != 8 or not 1 <= ids.shape[0] <= 4:
        raise ValueError("Expected one to four tokens with eight routed experts each")
    routes = ids.numel()
    if not (
        x.dtype == out.dtype == torch.bfloat16 and w.dtype == torch.uint8
        and ids.shape == weights.shape and ids.dtype in (torch.int32, torch.int64)
        and x.is_contiguous() and out.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()
        and routes_per_input in (1, 8) and x.shape == (routes // routes_per_input, k)
        and w.shape[2] * 2 == k and scales.shape == (w.shape[0], n, k // 32)
        and out.numel() == routes * n and n % block_n == 0 and k % block_k == 0
        and x.device == w.device == out.device == scales.device == ids.device == weights.device
    ):
        raise ValueError("Unsupported small-batch group-32 expert projection layout")
    _qwen4_expert_dot[(ids.numel(), triton.cdiv(n, block_n))](
        x, w, scales, ids, weights, out, k, n, routes_per_input, weighted,
        *w.stride(), *scales.stride(), block_n, block_k, num_warps=num_warps,
    )
