# Copyright (c) 2026 BAAI. All rights reserved.
"""Packed-word FP32 accumulation for MR-V100 group-32 routed experts."""
import torch
import triton
import triton.language as tl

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
def _words(X, W, S, I, Weights, Y, K: tl.constexpr, N: tl.constexpr,
           INPUT_ROUTES: tl.constexpr, WEIGHTED: tl.constexpr,
           WE: tl.constexpr, WN: tl.constexpr, SE: tl.constexpr, SN: tl.constexpr,
           BN: tl.constexpr, WORDS: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(I + route).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, WORDS)
    acc = tl.zeros((BN,), tl.float32)
    a = X + (route // INPUT_ROUTES) * K
    for tile in range(K // (8 * WORDS)):
        word = tile * WORDS + lane
        w = tl.load(W + expert * WE + n[:, None] * WN + word[None, :])
        scale = tl.load(S + expert * SE + n[:, None] * SN + word[None, :] // 4).to(tl.float32)
        x0, x1, x2, x3, x4, x5, x6, x7 = _x8_columns(a, word, WORDS)
        # Match the gfx1151 FP32 dequantization convention before the BF16 store.
        part = _dot_words(w, x0, x1, x2, x3, x4, x5, x6, x7) * scale
        acc += tl.sum(part, axis=1)
    if WEIGHTED:
        acc *= tl.load(Weights + route)
    tl.store(Y + route * N + n, acc.to(tl.bfloat16))


def qwen4_expert_word(x, w, out, scales, ids, weights, routes_per_input, weighted,
                      block_n, block_words, num_warps):
    n, k = w.shape[1], x.shape[-1]
    if not (
        ids.shape == weights.shape == (2, 8) and routes_per_input in (1, 8)
        and x.shape == (ids.numel() // routes_per_input, k) and w.shape == (256, n, k // 2)
        and scales.shape == (256, n, k // 32) and scales.stride(-1) == w.stride(-1) == 1
        and x.dtype == out.dtype == scales.dtype == torch.bfloat16 and w.dtype == torch.uint8
        and ids.dtype in (torch.int32, torch.int64) and out.numel() == ids.numel() * n
        and x.is_contiguous() and ids.is_contiguous() and weights.is_contiguous() and out.is_contiguous()
        and x.device == w.device == out.device == scales.device == ids.device == weights.device
        and n % block_n == 0 and k % (8 * block_words) == 0
    ):
        raise ValueError("Unsupported packed-word B2 expert projection layout")
    # Eight W4 codes share a word, and four words share one group-32 scale.
    word = w.view(torch.int32)
    _words[(ids.numel(), n // block_n)](
        x, word, scales, ids, weights, out, k, n, routes_per_input, weighted,
        *word.stride()[:2], *scales.stride()[:2], block_n, block_words,
        num_warps=num_warps, num_stages=1,
    )
