# SPDX-License-Identifier: Apache-2.0
"""One warp per routing slot and sixteen adjacent outputs. Triton owns the kernel entry."""
import torch
import triton
import triton.language as tl
from triton.language import core

@core.extern
def _gate(x, w, scales, lane, _semantic=None):
    signature = (tl.uint64, tl.uint64, tl.uint64, tl.int32)
    return core.extern_elementwise(
        "mr100_w4", "", [x, w, scales, lane],
        {signature: ("mr100_w4_gate_fragment", tl.float32)},
        is_pure=False, _semantic=_semantic,
    )


@core.extern
def _down(x, w, scales, lane, _semantic=None):
    signature = (tl.uint64, tl.uint64, tl.uint64, tl.int32)
    return core.extern_elementwise(
        "mr100_w4", "", [x, w, scales, lane],
        {signature: ("mr100_w4_down_fragment", tl.float32)},
        is_pure=False, _semantic=_semantic,
    )


@triton.jit
def _staged_expert(X, W, S, I, Weights, Y, N: tl.constexpr, K: tl.constexpr, WEIGHTED: tl.constexpr):
    route = tl.program_id(1)
    row = tl.program_id(0) * 16
    expert = tl.load(I + route).to(tl.int64)
    first_row = expert * N + row
    w = (W + first_row * (K // 2)).to(tl.uint64)
    scales = (S + first_row * (K // 32)).to(tl.uint64)
    lane = tl.arange(0, 64)
    if WEIGHTED:
        x = (X + route * K).to(tl.uint64)
        acc = _down(x, w, scales, lane) * tl.load(Weights + route)
    else:
        acc = _gate(X.to(tl.uint64), w, scales, lane)
    tl.store(Y + route * N + row + lane, acc.to(tl.bfloat16), mask=lane < 16)


def qwen4_expert_staged(x, w, out, scales, ids, weights, routes_per_input, weighted,
                        block_n, block_k, num_warps, *, bitcode):
    """Dispatch the linked one-warp kernel for contiguous MR-V100 B1 weights."""
    from flag_gems.fused.qwen4_w4a16_expert_dot import qwen4_expert_dot

    n, k = (2048, 512) if weighted else (1024, 2048)
    if (
        ids.shape == weights.shape == (1, 8)
        and ids.dtype in (torch.int32, torch.int64) and weights.dtype == torch.float32
        and routes_per_input == (1 if weighted else 8)
        and x.shape == (8 if weighted else 1, k)
        and w.shape == (256, n, k // 2) and scales.shape == (256, n, k // 32)
        and out.numel() == 8 * n
        and x.device == w.device == scales.device == out.device == ids.device == weights.device
        and x.dtype == scales.dtype == out.dtype == torch.bfloat16 and w.dtype == torch.uint8
        and all(t.is_contiguous() for t in (x, w, out, scales, ids, weights))
        and w.data_ptr() % 16 == 0
    ):
        _staged_expert[(n // 16, 8)](
            x, w, scales, ids, weights, out, n, k, weighted,
            num_warps=1, num_stages=1, extern_libs={"mr100_w4": bitcode},
        )
        return
    qwen4_expert_dot(x, w, out, scales, ids, weights, routes_per_input, weighted,
                     block_n, block_k, num_warps)
