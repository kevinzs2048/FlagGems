"""BF16 grouped-query attention value reduction for the Arm CPU backend."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["L"])
def _value_kernel(
    P,
    V,
    O,
    L,
    M: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    TILE: tl.constexpr,
):
    h = tl.program_id(0)
    m = tl.program_id(1)
    col = tl.program_id(2) * TILE + tl.arange(0, TILE)
    p = P + (h * M + m) * L
    v = V + (h // GROUP) * VS1 + col
    a = tl.full((TILE,), 0.0, tl.float32)
    b = tl.full((TILE,), 0.0, tl.float32)
    c = tl.full((TILE,), 0.0, tl.float32)
    d = tl.full((TILE,), 0.0, tl.float32)
    for t in range(L // 4):
        base = t * 4
        a = tl.fma(
            tl.load(p + base).to(tl.float32), tl.load(v + base * VS0).to(tl.float32), a
        )
        b = tl.fma(
            tl.load(p + base + 1).to(tl.float32),
            tl.load(v + (base + 1) * VS0).to(tl.float32),
            b,
        )
        c = tl.fma(
            tl.load(p + base + 2).to(tl.float32),
            tl.load(v + (base + 2) * VS0).to(tl.float32),
            c,
        )
        d = tl.fma(
            tl.load(p + base + 3).to(tl.float32),
            tl.load(v + (base + 3) * VS0).to(tl.float32),
            d,
        )
    for t in range(L // 4 * 4, L):
        a = tl.fma(
            tl.load(p + t).to(tl.float32), tl.load(v + t * VS0).to(tl.float32), a
        )
    tl.store(O + (h * M + m) * D + col, ((a + b) + c) + d)


def value_product(probs, values):
    h, m, l = probs.shape
    length, kv, d = values.shape
    assert (
        probs.device.type == values.device.type == "cpu"
        and probs.dtype == values.dtype == torch.bfloat16
    )
    assert (
        l == length
        and d == 256
        and h % kv == 0
        and probs.is_contiguous()
        and values.stride(-1) == 1
    )
    out = torch.empty((h, m, d), dtype=probs.dtype, device=probs.device)
    _value_kernel[(h, m, 4)](
        probs,
        values,
        out,
        l,
        m,
        d,
        h // kv,
        values.stride(0),
        values.stride(1),
        64,
        enable_fp_fusion=False,
    )
    return out
