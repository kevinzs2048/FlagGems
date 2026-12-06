# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.pad import constant_pad_nd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from .qwen4_decode_projection import qwen4_decode_projection
from .qwen4_pair_linear import qwen4_pair_linear


QWEN4_PAIR_TILES = {
    (256, 2048): (2, 2048, 4),
    (256, 8192): (2, 8192, 4),
    (640, 2048): (2, 512, 4),
    (1024, 2048): (2, 2048, 4),
    (2048, 512): (8, 64, 2),
    (9216, 2048): (2, 512, 4),
    (12288, 2048): (8, 64, 2),
}
QWEN4_PAIR_MODE = os.environ.get("FLAGGEMS_ILUVATAR_QWEN4_PAIR_LINEAR", "")
QWEN4_PAIR_ENABLED = QWEN4_PAIR_MODE in ("1", "preserve_selectors")
if QWEN4_PAIR_MODE == "preserve_selectors":
    # Retain the original reduction for the MoE router and QSA top-k indexer.
    QWEN4_PAIR_TILES = {
        shape: tile for shape, tile in QWEN4_PAIR_TILES.items()
        if shape not in ((256, 2048), (640, 2048))
    }

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("linear"),
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
@triton.heuristics(runtime.get_heuristic_config("linear"))
@triton.jit
def linear_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    M,
    N,
    K,
    stride_im,
    stride_ik,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_bn,
    BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_z = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)

    A = input_ptr + (ram[:, None] * stride_im + rk[None, :] * stride_ik)
    W = weight_ptr + (rk[:, None] * stride_wk + rbn[None, :] * stride_wn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        for _ in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            a = tl.load(A)
            b = tl.load(W)
            acc += tl.dot(a, b, allow_tf32=False)
            A += BLOCK_K * SPLIT_K * stride_ik
            W += BLOCK_K * SPLIT_K * stride_wk
    else:
        loop_num = tl.cdiv(K, BLOCK_K * SPLIT_K) - 1
        for _ in range(0, loop_num):
            a = tl.load(A)
            b = tl.load(W)
            acc += tl.dot(a, b, allow_tf32=False)
            A += BLOCK_K * SPLIT_K * stride_ik
            W += BLOCK_K * SPLIT_K * stride_wk

        _0 = tl.zeros((1, 1), dtype=output_ptr.dtype.element_ty)
        k_remaining = K - loop_num * (BLOCK_K * SPLIT_K)
        a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
        b = tl.load(W, mask=rk[:, None] < k_remaining, other=_0)
        acc += tl.dot(a, b, allow_tf32=False)

    if BIAS:
        bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0)
        acc = acc + bias[None, :]

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    C = output_ptr + (rm[:, None] * stride_om + rn[None, :] * stride_on)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    if SPLIT_K == 1:
        tl.store(C, acc.to(output_ptr.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(C, acc.to(output_ptr.dtype.element_ty), mask=mask)


_single_token_linear = linear_kernel.jit_function

# (output features, input features) -> (output tile, K tile, warps).
# The 2048 x 4096 contraction uses N=16. N=32 was slightly faster in isolation
# but produced rare BF16 differences during long decode.
_QWEN4_B1_TILES = {
    (256, 2048): (16, 256, 4),
    (256, 8192): (16, 256, 4),
    (640, 2048): (64, 256, 4),
    (1024, 2048): (64, 256, 4),
    (2048, 512): (16, 128, 2),
    (2048, 4096): (16, 128, 2),
}


_QWEN4_DECODE_PROJECTIONS = {(1, 2048), (64, 2048), (272, 8192)}
# Physical (output features, input features) used by this model. Keep the
# generic padding implementation for unrelated BF16 linear shapes.
_QWEN4_PAD_SHAPES = _QWEN4_DECODE_PROJECTIONS.union(
    _QWEN4_B1_TILES, QWEN4_PAIR_TILES,
    {(8192, 256), (10240, 2048), (12288, 2048), (248320, 2048)},
)


@lru_cache(maxsize=None)
def _is_mr_v100(device):
    return torch.cuda.get_device_name(device) == "Iluvatar MR-V100"


def linear(input, weight, bias=None):
    logger.debug("GEMS_ILUVATAR LINEAR")

    input_dim = input.dim()
    if input_dim == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    batch_size = 1
    for dim in batch_dims:
        batch_size *= dim
    M = batch_size
    K = input.shape[-1]
    N = weight.shape[0]

    if (os.environ.get("MR100_TLE_TRIAL") == "1" and bias is None
            and (N, K) in ((8192, 256), (9216, 2048), (256, 2048), (2048, 4096))
            and input.dtype == weight.dtype == torch.bfloat16
            and weight.is_contiguous() and input.is_contiguous()):
        from .qwen4_tle_gemm import trial_linear
        trial = trial_linear(input, weight, M, N, K)
        if trial is not None:
            return trial.squeeze(0) if single_1d else trial

    small_decode = (
        1 <= M <= 4
        and input.dtype == weight.dtype == torch.bfloat16
        and (N, K) in _QWEN4_PAD_SHAPES
        and _is_mr_v100(input.device)
    )
    if (
        small_decode and bias is None
        and (N, K) in _QWEN4_DECODE_PROJECTIONS
        and input.is_contiguous() and weight.is_contiguous()
    ):
        with torch_device_fn.device(input.device):
            output = qwen4_decode_projection(input, weight)
        return output.squeeze(0) if single_1d else output

    if (
        QWEN4_PAIR_ENABLED and M == 2 and bias is None
        and input.dtype == weight.dtype == torch.bfloat16
        and input.is_contiguous() and weight.is_contiguous() and (N, K) in QWEN4_PAIR_TILES
    ):
        with torch_device_fn.device(input.device):
            return qwen4_pair_linear(input, weight, *QWEN4_PAIR_TILES[(N, K)])

    input_flat = input.view(M, K)
    # MR-V100 BF16 matrix instructions need a complete input row tile for
    # short prefill. Keep the single-row decode and larger matrices as-is.
    pad_small_batch = input.dtype == torch.bfloat16 and 1 < M < 16
    if pad_small_batch:
        if small_decode:
            # Keep the physical BF16 tile required by MR-V100. The Triton pad
            # copies the live rows and fills the tail in one launch.
            input_flat = constant_pad_nd(input_flat, (0, 0, 0, 16 - M))
        else:
            input_flat = torch.cat((input_flat, input_flat.new_zeros((16 - M, K))))
        M = 16
    tile = None
    if (small_decode and M == 1 and bias is None
            and input_flat.is_contiguous() and weight.is_contiguous()):
        tile = _QWEN4_B1_TILES.get((N, K))

    weight = weight.contiguous()
    output = torch.empty((M, N), device=input.device, dtype=input.dtype)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        META.get("SPLIT_K", 1),
    )

    with torch_device_fn.device(input.device):
        kernel = linear_kernel
        options = {}
        if tile is not None:
            bn, bk, warps = tile
            kernel = _single_token_linear
            options = dict(BLOCK_M=1, BLOCK_N=bn, BLOCK_K=bk, EVEN_K=True,
                           num_warps=warps, num_stages=2)
        kernel[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            weight.stride(0),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            bias.stride(0) if bias is not None else 0,
            BIAS=bias is not None,
            GROUP_M=8,
            SPLIT_K=1,
            **options,
        )

    if pad_small_batch:
        output = output[:batch_size]
    output = output.view(*batch_dims, N)
    if single_1d:
        output = output.squeeze(0)
    return output
