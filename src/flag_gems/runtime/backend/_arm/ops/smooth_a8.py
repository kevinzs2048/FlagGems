"""Prepare symmetric per-row A8 codes for groupwise Arm matmul."""

import ctypes
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cpu import libdevice


@triton.jit(do_not_specialize_on_alignment=["X", "S", "Y", "R"])
def _smooth_rows(
    X,
    S,
    Y,
    R,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    PACKED: tl.constexpr,
    UNIT: tl.constexpr = False,
    GATE_UP: tl.constexpr = False,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE + cols, cols < K, 0).to(tl.float32)
    if GATE_UP:
        up = tl.load(X + row * STRIDE + K + cols, cols < K, 0).to(tl.float32)
        gate = tl.div_rn(x, 1.0 + tl.exp(-x)).to(tl.bfloat16).to(tl.float32)
        x = (gate * up).to(tl.bfloat16).to(tl.float32)
    if UNIT:
        smoothed = x
    else:
        sc = tl.load(S + cols, cols < K, 1)
        smoothed = tl.div_rn(x, sc).to(tl.bfloat16).to(tl.float32)
    step = tl.div_rn(tl.max(tl.abs(smoothed), axis=0), 127.0)
    q = libdevice.rint(tl.div_rn(smoothed, tl.where(step > 0, step, 1.0)))
    stride = K + 40 if PACKED else K + 32
    tl.store(
        Y + row * stride + cols, tl.maximum(-127.0, tl.minimum(127.0, q)), cols < K
    )
    pad = tl.arange(0, 32)
    tl.store(
        Y + row * stride + K + pad,
        tl.where(pad == 30, -128.0, tl.where(pad == 31, 127.0, 0.0)),
    )
    if PACKED:
        metadata = (Y + row * stride + K + 32).to(tl.pointer_type(tl.int32))
        tl.store(metadata, 0)
        tl.store(metadata + 1, 0x3F800000)
    tl.store(R + row, step)


@lru_cache(maxsize=32)
def _one_row(k, stride, packed_lhs, unit):
    # The CPU compiler exports a one-program entry with only the four tensor
    # pointers in its ABI. The dtype and stride are fixed by this cache key.
    x = torch.empty(k, dtype=torch.bfloat16)
    s = torch.empty(k, dtype=torch.float32)
    y = torch.empty(k + 40, dtype=torch.int8 if packed_lhs else torch.float32)
    r = torch.empty(1, dtype=torch.float32)
    kernel = _smooth_rows.warmup(
        x,
        s,
        y,
        r,
        k,
        stride,
        triton.next_power_of_2(k),
        packed_lhs,
        unit,
        grid=(1,),
        enable_fp_fusion=False,
        enable_single_program_entry=True,
    )
    lib = ctypes.CDLL(kernel.metadata_group[kernel.name + ".so"])
    fn = getattr(lib, kernel.metadata.single_program_name)
    fn.argtypes = [ctypes.c_void_p] * 4
    fn.restype = None
    return kernel, lib, fn


def smooth_rows(x, scale, packed_lhs=False, *, unit=False, gate_up=False):
    assert (
        x.device.type == scale.device.type == "cpu"
        and x.dtype == torch.bfloat16
        and scale.dtype == torch.float32
    )
    m, k = x.shape
    if gate_up:
        assert k % 2 == 0 and m > 1
        k //= 2
    assert scale.shape == (k,) and scale.is_contiguous()
    if x.stride(1) != 1:
        x = x.contiguous()
    packed = torch.empty(
        (m, k + (40 if packed_lhs else 32)),
        dtype=torch.int8 if packed_lhs else torch.float32,
        device=x.device,
    )
    scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m == 1 and x.dtype == torch.bfloat16 and scale.dtype == torch.float32:
        _one_row(k, x.stride(0), packed_lhs, unit)[2](
            x.data_ptr(), scale.data_ptr(), packed.data_ptr(), scales.data_ptr()
        )
        return packed, scales
    _smooth_rows[(m,)](
        x,
        scale,
        packed,
        scales,
        k,
        x.stride(0),
        triton.next_power_of_2(k),
        packed_lhs,
        unit,
        gate_up,
        enable_fp_fusion=False,
    )
    return packed, scales
