# SPDX-License-Identifier: Apache-2.0
"""Small-batch BF16 gate, HC and linear-attention projections for Iluvatar."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_dot(X, W, P, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
                 BN: tl.constexpr, STEPS: tl.constexpr):
    tile_n = tl.program_id(0)
    tile_k = tl.program_id(1)
    token = tl.program_id(2)
    X += token * K
    P += token * (K // BK) * N
    n = tile_n * BN + tl.arange(0, BN)
    row = tl.arange(0, 16)
    lane = tl.arange(0, BK)
    for i in tl.static_range(STEPS):
        split = tile_k * STEPS + i
        k = split * BK + lane
        x = tl.load(X + k)
        a = tl.broadcast_to(x[None, :], (16, BK))
        b = tl.load(W + n[None, :] * K + k[:, None], mask=n[None, :] < N, other=0)
        v = tl.dot(a, b, allow_tf32=False)
        tl.store(P + (split + row[:, None]) * N + n[None, :], v,
                 mask=(row[:, None] == 0) & (n[None, :] < N))


@triton.jit
def _add_partials(P, Out, N: tl.constexpr, SPLITS: tl.constexpr, BN: tl.constexpr):
    token = tl.program_id(1)
    P += token * SPLITS * N
    Out += token * N
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BN,), 0, tl.float32)
    for i in tl.static_range(SPLITS):
        acc += tl.load(P + i * N + n, mask=n < N, other=0.0)
    tl.store(Out + n, acc.to(tl.bfloat16), mask=n < N)


def _split_decode_linear(x, w, bk):
    bn, num_warps, steps = 16, 1, 1
    n, k = w.shape
    tokens = x.numel() // k
    partials = torch.empty((tokens, k // bk, n), device=x.device, dtype=torch.float32)
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    _partial_dot[(triton.cdiv(n, bn), k // (bk * steps), tokens)](
        x, w, partials, n, k, bk, bn, steps, num_warps=num_warps)
    _add_partials[(triton.cdiv(n, 16), tokens)](partials, out, n, k // bk, 16, num_warps=1)
    return out


@triton.jit
def _gate_gemv(X, W, Out, K: tl.constexpr):
    token = tl.program_id(0)
    k = tl.arange(0, K)
    a = tl.load(X + token * K + k).to(tl.float32)
    b = tl.load(W + k).to(tl.float32)
    product = a*b
    value = tl.sum(product, axis=0)
    error = tl.sum(tl.abs(product),axis=0)*0.000003
    if (value-error).to(tl.bfloat16) != (value+error).to(tl.bfloat16):
        value = tl.sum(a.to(tl.float64)*b.to(tl.float64),axis=0).to(tl.float32)
    tl.store(Out+token,value.to(tl.bfloat16))



def qwen4_decode_projection(x, weight):
    n, k = weight.shape
    if n != 1:
        return _split_decode_linear(x, weight, 128 if n == 272 else 64)
    out = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
    _gate_gemv[(x.numel() // k,)](x, weight, out, k, num_warps=4)
    return out
