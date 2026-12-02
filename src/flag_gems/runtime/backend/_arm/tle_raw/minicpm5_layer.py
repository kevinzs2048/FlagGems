"""Bind cached Triton CPU entries once before the single-sequence graph executes."""
import ctypes
import sys
from functools import lru_cache
from pathlib import Path

import torch

@lru_cache(maxsize=1)
def layer_decode_ops():
    directory = Path(__file__).resolve().parent / "lib"
    if sys.platform == "darwin":
        torch.ops.load_library(str(directory / "libflag_gems_minicpm5_layer.dylib"))
        return torch.ops.flag_gems_arm_minicpm5, ()
    if sys.platform != "linux":
        raise RuntimeError("MiniCPM5 Arm layer kernels require Darwin or Linux")
    native_path = directory / "libflag_gems_minicpm5_layer.so"
    torch.ops.load_library(str(native_path))
    from ..quantized_linear.routed_w4a8_g32_kai import _p1_abi, _shared_input, _expert, _reduce
    _, kr, sr, common, down = _p1_abi()
    f = torch.empty(1, dtype=torch.float32)
    u = torch.empty(1, dtype=torch.uint8)
    i = torch.empty(1, dtype=torch.int64)
    modules = [
        _shared_input.warmup(f, u, kr, sr, grid=(1,)),
        _expert.warmup(u, i, u, u, f, f, u, f, down, kr, sr, grid=(16,), enable_fp_fusion=False),
        _reduce.warmup(f, f, f, grid=(32,), enable_fp_fusion=False),
    ]
    objects = [ctypes.CDLL(k.metadata_group[k.name + ".so"]) for k in modules]
    addresses = [ctypes.cast(getattr(so, k.name), ctypes.c_void_p) for so,k in zip(objects,modules)]
    native = ctypes.CDLL(str(native_path))
    bind_entries = native.flag_gems_bind_minicpm5_layer_entries
    bind_entries.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int64]*2
    bind_entries.restype = None
    bind_entries(*addresses, common, down)
    # Keep the compiled modules and dlopen handles alive for every forward.
    return torch.ops.flag_gems_arm_minicpm5, (native, modules, objects)
