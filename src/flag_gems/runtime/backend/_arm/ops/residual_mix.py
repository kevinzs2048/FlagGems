"""Single-token operations for a four-branch BF16 residual stream."""

import ctypes
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=["G", "X", "Y"])
def _mix(G, X, Y, H: tl.constexpr):
    cols = tl.arange(0, H)
    acc = tl.full((H,), 0, tl.float32)
    for branch in tl.static_range(4):
        offset = branch * H + cols
        logits = tl.load(G + offset).to(tl.float32)
        gate = tl.div_rn(1.0, 1.0 + tl.exp(-logits)).to(tl.bfloat16).to(tl.float32)
        values = tl.load(X + offset).to(tl.float32)
        acc += (gate * values).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + cols, acc * 0.25)


@triton.jit(do_not_specialize_on_alignment=["X", "Y", "I", "OUT"])
def _residual(X, Y, I, OUT, H: tl.constexpr):
    cols = tl.arange(0, H)
    values = tl.load(Y + cols).to(tl.float32)
    for branch in tl.static_range(4):
        gain = tl.load(I + branch).to(tl.float32)
        acc = tl.load(X + branch * H + cols).to(tl.float32)
        tl.store(
            OUT + branch * H + cols,
            acc + (gain * values).to(tl.bfloat16).to(tl.float32),
        )


@triton.jit(do_not_specialize_on_alignment=["X", "W", "HIST", "Y"])
def _conv_step(X, W, HIST, Y, C: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    val = tl.load(HIST + cols).to(tl.float32) * tl.load(W + cols * WIDTH).to(tl.float32)
    for j in tl.static_range(1, WIDTH - 1):
        old = tl.load(HIST + j * C + cols)
        val += old.to(tl.float32) * tl.load(W + cols * WIDTH + j).to(tl.float32)
        tl.store(HIST + (j - 1) * C + cols, old)
    cur = tl.load(X + cols)
    val += cur.to(tl.float32) * tl.load(W + cols * WIDTH + WIDTH - 1).to(tl.float32)
    tl.store(HIST + (WIDTH - 2) * C + cols, cur)
    rounded = val.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + cols, tl.div_rn(rounded, 1.0 + tl.exp(-rounded)))


@lru_cache(maxsize=16)
def _entry(kernel_fn, arg_count, *constants):
    # The CPU backend exports a one-program ABI containing tensor pointers only.
    buf = torch.empty(1, dtype=torch.bfloat16)
    compiled = kernel_fn.warmup(
        *([buf] * arg_count),
        *constants,
        grid=(1,),
        enable_fp_fusion=False,
        enable_single_program_entry=True,
    )
    lib = ctypes.CDLL(compiled.metadata_group[compiled.name + ".so"])
    fn = getattr(lib, compiled.metadata.single_program_name)
    fn.argtypes = [ctypes.c_void_p] * arg_count
    fn.restype = None
    return compiled, lib, fn


def mix_branches(logits, x):
    h = x.shape[1] // 4
    y = x.new_empty((1, h))
    _entry(_mix, 3, h)[2](logits.data_ptr(), x.data_ptr(), y.data_ptr())
    return y


def inject_residual(x, y, gain):
    out = torch.empty_like(x)
    _entry(_residual, 4, y.shape[1])[2](
        x.data_ptr(), y.data_ptr(), gain.data_ptr(), out.data_ptr()
    )
    return out


def conv_step(x, w, hist):
    channels, width = w.shape
    assert w.is_contiguous() and hist.is_contiguous() and channels % 256 == 0
    out = x.new_empty((1, channels))
    _conv_step[(channels // 256,)](
        x, w, hist, out, channels, width, 256, enable_fp_fusion=False, num_cpu_threads=1
    )
    return out


@lru_cache(maxsize=1)
def _fp32_sigmoid_table():
    bf = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return bf.float().sigmoid()


@triton.jit(do_not_specialize_on_alignment=["Y", "Z", "W", "INV", "TABLE", "OUT"])
def _gate_with_inv(Y, Z, W, INV, TABLE, OUT, WIDTH: tl.constexpr, HEADS: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    weight = tl.load(W + cols).to(tl.float32)
    for head in range(0, HEADS):
        offset = head * WIDTH + cols
        val = tl.load(Y + offset).to(tl.float32)
        norm = (val * tl.load(INV + head)).to(tl.bfloat16).to(tl.float32)
        weighted = (norm * weight).to(tl.bfloat16).to(tl.float32)
        bits = tl.load(Z + offset).to(tl.uint16, bitcast=True).to(tl.int32)
        tl.store(OUT + offset, weighted * tl.load(TABLE + bits))


@lru_cache(maxsize=2)
def _gdn_gate_entry(width, heads):
    bf = torch.empty(1, dtype=torch.bfloat16)
    f32 = torch.empty(1, dtype=torch.float32)
    k = _gate_with_inv.warmup(
        bf,
        bf,
        bf,
        f32,
        f32,
        bf,
        width,
        heads,
        grid=(1,),
        enable_fp_fusion=False,
        enable_single_program_entry=True,
    )
    lib = ctypes.CDLL(k.metadata_group[k.name + ".so"])
    fn = getattr(lib, k.metadata.single_program_name)
    fn.argtypes = [ctypes.c_void_p] * 6
    fn.restype = None
    return k, lib, fn


def gate_norm(y, z, w):
    _, heads, width = y.shape
    assert (
        w.is_contiguous()
        and y.is_contiguous()
        and z.stride(-1) == 1
        and z.stride(-2) == width
    )
    # Retain the reference FP32 reduction and reciprocal-square-root rounding.
    inv = (y.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    out = torch.empty_like(y)
    _gdn_gate_entry(width, heads)[2](
        y.data_ptr(),
        z.data_ptr(),
        w.data_ptr(),
        inv.data_ptr(),
        _fp32_sigmoid_table().data_ptr(),
        out.data_ptr(),
    )
    return out


@lru_cache(maxsize=1)
def _bf16_tables():
    # BF16 values index exact outputs of the original PyTorch pointwise operations.
    bf = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return bf.sigmoid(), torch.nn.functional.silu(bf / 4), 2 * (bf / 4).sigmoid()


@triton.jit(do_not_specialize_on_alignment=["PROJ", "SILU", "GAIN", "LOW", "I"])
def _low_gain(PROJ, SILU, GAIN, LOW, I):
    row = tl.program_id(0)
    PROJ += row * 260
    LOW += row * 256
    I += row * 4
    idx = tl.arange(0, 256)
    b = tl.load(PROJ + idx).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(LOW + idx, tl.load(SILU + b))
    j = tl.arange(0, 4)
    c = tl.load(PROJ + 256 + j).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(I + j, tl.load(GAIN + c))


@triton.jit(do_not_specialize_on_alignment=["G", "X", "TAB", "OUT"])
def _table_mix(G, X, TAB, OUT, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    G += row * 4 * H
    X += row * 4 * H
    OUT += row * H
    for off in range(0, H, BLOCK):
        c = off + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK,), 0, tl.float32)
        for j in tl.static_range(4):
            idx = j * H + c
            bits = tl.load(G + idx).to(tl.uint16, bitcast=True).to(tl.int32)
            gate = tl.load(TAB + bits).to(tl.float32)
            x = tl.load(X + idx).to(tl.float32)
            acc += (gate * x).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + c, acc * 0.25)


def low_gain(proj):
    m = proj.shape[0]
    assert proj.shape == (m, 260) and proj.is_contiguous()
    low = proj.new_empty((m, 256))
    inject = proj.new_empty((m, 4))
    _, silu, gain = _bf16_tables()
    if m != 1:
        _low_gain[(m,)](proj, silu, gain, low, inject, enable_fp_fusion=False)
        return low, inject
    _entry(_low_gain, 5)[2](
        proj.data_ptr(),
        silu.data_ptr(),
        gain.data_ptr(),
        low.data_ptr(),
        inject.data_ptr(),
    )
    return low, inject


def table_mix(logits, x):
    m, width = x.shape
    h = width // 4
    assert (
        h == 2048
        and logits.shape == x.shape == (m, 8192)
        and x.is_contiguous()
        and logits.is_contiguous()
    )
    out = x.new_empty((m, h))
    table = _bf16_tables()[0]
    if m != 1:
        _table_mix[(m,)](logits, x, table, out, h, 64, enable_fp_fusion=False)
        return out
    _entry(_table_mix, 4, h, 32)[2](
        logits.data_ptr(), x.data_ptr(), table.data_ptr(), out.data_ptr()
    )
    return out


@lru_cache(maxsize=1)
def silu_bf16_table():
    bf = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return torch.nn.functional.silu(bf)


@triton.jit(do_not_specialize_on_alignment=["X", "W", "HIST", "Y", "TAB"])
def _conv_table(X, W, HIST, Y, TAB, C: tl.constexpr, B: tl.constexpr):
    for off in range(0, C, B):
        col = off + tl.arange(0, B)
        a = tl.load(HIST + col)
        b = tl.load(HIST + C + col)
        c = tl.load(HIST + 2 * C + col)
        x = tl.load(X + col)
        acc = a.to(tl.float32) * tl.load(W + col).to(tl.float32)
        acc += b.to(tl.float32) * tl.load(W + C + col).to(tl.float32)
        acc += c.to(tl.float32) * tl.load(W + 2 * C + col).to(tl.float32)
        acc += x.to(tl.float32) * tl.load(W + 3 * C + col).to(tl.float32)
        idx = acc.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        tl.store(Y + col, tl.load(TAB + idx))
        tl.store(HIST + col, b)
        tl.store(HIST + C + col, c)
        tl.store(HIST + 2 * C + col, x)


def table_conv_step(x, transposed_w, history):
    _, channels = x.shape
    assert transposed_w.shape == (4, channels) and history.shape == (3, channels)
    assert (
        x.stride(-1) == 1
        and transposed_w.is_contiguous()
        and history.is_contiguous()
        and channels % 64 == 0
    )
    out = torch.empty_like(x)
    _entry(_conv_table, 5, channels, 64)[2](
        x.data_ptr(),
        transposed_w.data_ptr(),
        history.data_ptr(),
        out.data_ptr(),
        silu_bf16_table().data_ptr(),
    )
    return out


@triton.jit(do_not_specialize_on_alignment=["X", "DOWN", "G", "SHARED", "SG", "I", "Y"])
def _finish(X, DOWN, G, SHARED, SG, I, Y, H: tl.constexpr, B: tl.constexpr):
    shared_gate = tl.load(SG).to(tl.float32)
    for off in range(0, H, B):
        c = off + tl.arange(0, B)
        val = tl.full((B,), 0, tl.float32)
        for expert in tl.static_range(8):
            row = tl.load(DOWN + expert * H + c).to(tl.float32)
            weight = tl.load(G + expert).to(tl.float32)
            term = (row * weight).to(tl.bfloat16).to(tl.float32)
            val = (val + term).to(tl.bfloat16).to(tl.float32)
        shared = (
            (tl.load(SHARED + c).to(tl.float32) * shared_gate)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        val = (val + shared).to(tl.bfloat16).to(tl.float32)
        for branch in tl.static_range(4):
            gain = tl.load(I + branch).to(tl.float32)
            residual = tl.load(X + branch * H + c).to(tl.float32)
            inc = (val * gain).to(tl.bfloat16).to(tl.float32)
            tl.store(Y + branch * H + c, residual + inc)


def finish_experts(residual, down, gates, shared, shared_gate, inject):
    h = shared.shape[-1]
    assert (
        down.shape == (8, h)
        and residual.shape == (1, 4 * h)
        and inject.numel() == 4
        and gates.numel() == 8
        and h % 64 == 0
    )
    out = torch.empty_like(residual)
    _entry(_finish, 7, h, 64)[2](
        residual.data_ptr(),
        down.data_ptr(),
        gates.data_ptr(),
        shared.data_ptr(),
        shared_gate.data_ptr(),
        inject.data_ptr(),
        out.data_ptr(),
    )
    return out
