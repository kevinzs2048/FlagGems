"""SME prefill projection preserving the 32-lane Arm BF16 dot reduction."""

import ctypes
from functools import lru_cache
from pathlib import Path
import platform
import subprocess

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cpu.tle_ops import raw_call


@lru_cache(maxsize=1)
def _library():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    path = (
        Path(__file__).resolve().parents[1]
        / "tle_raw/lib/libflag_gems_ordered_bf16.dylib"
    )
    if not path.is_file():
        return None
    flag = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "hw.optional.arm.FEAT_SME2"],
        capture_output=True,
        text=True,
    )
    if flag.returncode or flag.stdout.strip() != "1":
        return None
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    return lib if lib.flag_gems_ordered_sme_width() == 16 else None


@triton.jit(
    do_not_specialize_on_alignment=["A", "W", "Y"], do_not_specialize=["M", "THREADS"]
)
def _ordered(A, W, Y, M, N: tl.constexpr, K: tl.constexpr, THREADS):
    raw_call(
        "flag_gems_ordered_bf16",
        A.to(tl.uint64),
        W.to(tl.uint64),
        Y.to(tl.uint64),
        M.to(tl.int64),
        tl.full((), N, tl.int64),
        tl.full((), K, tl.int64),
        THREADS.to(tl.int64),
        result_dtype=None,
    )


def _panel(x):
    rows, k = x.shape
    if rows % 16:
        x = F.pad(x, (0, 0, 0, 16 - rows % 16))
    return (
        x.view(-1, 16, k // 32, 32)
        .permute(0, 3, 2, 1)
        .to(dtype=torch.float32, memory_format=torch.contiguous_format)
    )


def ordered_bf16_linear(x, w):
    if x.ndim != 2 or w.ndim != 2:
        return F.linear(x, w)
    m, k = x.shape
    n = w.shape[0]
    if (
        m != 512
        or (n, k) not in {(260, 8192), (256, 8192), (8192, 256)}
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.device.type != "cpu"
        or w.device.type != "cpu"
        or w.shape[1] != k
        or torch.is_grad_enabled()
        or _library() is None
    ):
        return F.linear(x, w)
    out = x.new_empty((m, n))
    _ordered[(1,)](_panel(x), _panel(w), out, m, n, k, torch.get_num_threads())
    return out
