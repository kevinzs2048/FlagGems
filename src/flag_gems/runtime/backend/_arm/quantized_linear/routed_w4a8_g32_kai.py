# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""P1 single-token expert decode with Triton control flow and KAI CPU TLE leaves."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cpu.tle_ops import raw_call


@lru_cache(maxsize=1)
def _p1_abi():
    # Use the same microkernel and packed layout as this Linux Arm PyTorch build.
    lib = ctypes.CDLL(str(Path(torch.__file__).parent / "lib/libtorch_cpu.so"), mode=ctypes.RTLD_GLOBAL)
    name = "matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod"
    process = ctypes.CDLL(None)
    for symbol in ("kai_run_" + name, "kai_run_lhs_quant_pack_qai8dxp_f32"):
        resolved = ctypes.cast(getattr(process, symbol), ctypes.c_void_p).value
        expected = ctypes.cast(getattr(lib, symbol), ctypes.c_void_p).value
        if resolved != expected:
            raise RuntimeError(f"P1 TLE Raw requires the pinned libtorch_cpu.so export for {symbol}")
    def geometry(which):
        f = getattr(lib, f"kai_get_{which}_" + name)
        f.argtypes = []
        f.restype = ctypes.c_size_t
        return f()
    kr, sr = geometry("kr"), geometry("sr")
    size = lib.kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32
    size.argtypes = [ctypes.c_size_t] * 5
    size.restype = ctypes.c_size_t
    return lib, kr, sr, size(1, 2048, 1, kr, sr), size(1, 512, 1, kr, sr)


@triton.jit
def _size(x):
    return tl.cast(x, tl.uint64)


@triton.jit
def _pack(x, packed, width: tl.constexpr, kr: tl.constexpr, sr: tl.constexpr):
    raw_call("kai_run_lhs_quant_pack_qai8dxp_f32",
             _size(1), _size(width), _size(1), _size(kr), _size(sr), _size(0),
             x.to(tl.uint64), _size(width * 4), packed.to(tl.uint64), result_dtype=None)


@triton.jit
def _shared_input(x, packed, kr: tl.constexpr, sr: tl.constexpr):
    _pack(x, packed, 2048, kr, sr)


@triton.jit
def _gemv(lhs, rhs, out, n: tl.constexpr, k: tl.constexpr):
    raw_call("kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod",
             _size(1), _size(n), _size(k), _size(32), lhs.to(tl.uint64), rhs.to(tl.uint64),
             out.to(tl.uint64), _size(n * 4), _size(4), tl.cast(-float("inf"), tl.float32),
             tl.cast(float("inf"), tl.float32), result_dtype=None)


@triton.jit
def _expert(packed, ids, w13, w2, gu, act, hidden, partial,
            down_stride: tl.constexpr, kr: tl.constexpr, sr: tl.constexpr):
    slot = tl.program_id(0)
    expert = tl.load(ids + slot)
    row = gu + slot * 1024
    _gemv(packed, w13 + expert * 1187840, row, 1024, 2048)
    col = tl.arange(0, 512)
    gate = tl.load(row + col)
    up = tl.load(row + 512 + col)
    mid = act + slot * 512
    tl.store(mid + col, (gate / (1.0 + tl.exp(-gate))) * up)
    lhs = hidden + slot * down_stride
    _pack(mid, lhs, 512, kr, sr)
    _gemv(lhs, w2 + expert * 2048 * 296, partial + slot * 2048, 2048, 512)


@triton.jit
def _reduce(values, gates, out):
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((64,), 0, tl.float32)
    for i in tl.static_range(16):
        acc += tl.load(values + i * 2048 + col) * tl.load(gates + i)
    tl.store(out + col, acc)
