# Copyright 2026, The FlagOS Contributors.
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

import functools
import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)


_GEMV_MAX_M = 5

_GEMV_BLOCK_N = 64
_GEMV_BLOCK_K = 128
_GEMV_SPLIT_K = 16
_GEMV_NUM_WARPS = 4
_GEMV_NUM_STAGES = 3

# Score threshold on M*(N*K)**1.5 for materialising an fp32 weight as (K, N).
_TRANSPOSE_MIN_SCORE = 1.5e11


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("linear"),
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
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
    # Bias is present or not
    BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """
    Linear kernel: y = x @ W^T + b
    - input: (M, K) where M is batch size (flattened), K is in_features
    - weight: (N, K) where N is out_features
    - bias: (N,) optional
    - output: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    input_ptrs = input_ptr + (offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik)

    weight_ptrs = weight_ptr + (
        offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # The m and n side of both masks is loop-invariant; only the k side moves.
    input_mask_m = offs_m < M
    weight_mask_n = offs_n < N

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # The k side of both masks moves with the loop; the m and n sides do not.
        mask_k = offs_k < (K - k * BLOCK_SIZE_K)

        # Load input and weight blocks
        a = tl.load(input_ptrs, mask=input_mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(
            weight_ptrs, mask=mask_k[:, None] & weight_mask_n[None, :], other=0.0
        )

        # Compute dot product
        accumulator += tl.dot(a, b, allow_tf32=False)

        # Move to next block
        input_ptrs += BLOCK_SIZE_K * stride_ik
        weight_ptrs += BLOCK_SIZE_K * stride_wk

    output_ptrs = output_ptr + (
        offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )

    output_mask = input_mask_m[:, None] & weight_mask_n[None, :]

    # Add bias if present
    if BIAS:
        bias_ptrs = bias_ptr + offs_n * stride_bn
        bias = tl.load(bias_ptrs, mask=weight_mask_n, other=0.0)
        accumulator = accumulator + bias

    # Store result
    output = accumulator.to(output_ptr.dtype.element_ty)
    tl.store(output_ptrs, output, mask=output_mask)


@triton.jit
def linear_gemv_kernel(
    input_ptr,
    weight_ptr,
    partial_ptr,
    N,
    K,
    stride_im,
    stride_ik,
    stride_wn,
    stride_wk,
    stride_pm,
    stride_pn,
    stride_pk,
    K_CHUNK,
    bias_ptr,
    stride_bn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    DIRECT: tl.constexpr,
    BIAS: tl.constexpr,
):
    """partial[m, sk, n] = sum over this split's k range of x[m, k] * W[n, k]; the
    caller sets BLOCK_SIZE_M == M, so the work is exactly M*N*K multiply-adds.
    DIRECT (a single split): partial_ptr is the output; the bias add and the cast
    happen here, so no reduce launch is needed."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N

    k_start = pid_k * K_CHUNK
    k_end = tl.minimum(k_start + K_CHUNK, K)

    for m in range(0, BLOCK_SIZE_M):
        acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        for k in range(0, tl.cdiv(K_CHUNK, BLOCK_SIZE_K)):
            offs_k = k_start + k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            mask_k = offs_k < k_end
            x = tl.load(
                input_ptr + m * stride_im + offs_k * stride_ik,
                mask=mask_k,
                other=0.0,
            )
            w = tl.load(
                weight_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_k[None, :] & mask_n[:, None],
                other=0.0,
            )
            acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
        if DIRECT:
            if BIAS:
                acc += tl.load(bias_ptr + offs_n * stride_bn, mask=mask_n, other=0.0)
            tl.store(
                partial_ptr + m * stride_pm + offs_n * stride_pn,
                acc.to(partial_ptr.dtype.element_ty),
                mask=mask_n,
            )
        else:
            tl.store(
                partial_ptr + m * stride_pm + pid_k * stride_pk + offs_n * stride_pn,
                acc,
                mask=mask_n,
            )


@triton.jit
def linear_gemv_reduce_kernel(
    partial_ptr,
    bias_ptr,
    output_ptr,
    M,
    N,
    stride_pm,
    stride_pn,
    stride_pk,
    stride_om,
    stride_on,
    stride_bn,
    SPLIT_K,
    BIAS: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Sum the split-k partials, add bias, cast to the output dtype."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N

    for m in range(0, M):
        acc = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
        for sk in range(0, SPLIT_K):
            acc += tl.load(
                partial_ptr + m * stride_pm + sk * stride_pk + offs_n * stride_pn,
                mask=mask_n,
                other=0.0,
            )
        if BIAS:
            acc += tl.load(bias_ptr + offs_n * stride_bn, mask=mask_n, other=0.0)
        tl.store(
            output_ptr + m * stride_om + offs_n * stride_on,
            acc.to(output_ptr.dtype.element_ty),
            mask=mask_n,
        )


@triton.jit
def linear_transpose_kernel(
    src_ptr,
    dst_ptr,
    N,
    K,
    stride_sn,
    stride_sk,
    stride_dk,
    stride_dn,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """dst (K, N) = src (N, K)^T, both read through explicit strides. Stands in for
    weight.t().contiguous(), which faults in the registered copy_ path."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

    src_ptrs = src_ptr + offs_n[:, None] * stride_sn + offs_k[None, :] * stride_sk
    src_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
    value = tl.load(src_ptrs, mask=src_mask, other=0.0)

    dst_ptrs = dst_ptr + offs_k[:, None] * stride_dk + offs_n[None, :] * stride_dn
    dst_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    tl.store(dst_ptrs, tl.trans(value), mask=dst_mask)


def _transpose_weight(weight):
    """Materialise a (K, N) contiguous copy of an (N, K) weight."""
    N, K = weight.shape
    out = torch.empty((K, N), device=weight.device, dtype=weight.dtype)
    block_n = 64
    block_k = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
    with torch_device_fn.device(weight.device):
        linear_transpose_kernel[grid](
            weight,
            out,
            N,
            K,
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            num_warps=4,
        )
    return out


def _bias_stride(bias):
    return bias.stride(-1) if bias is not None else 0


def _may_transpose(weight, M):
    """Whether this shape is worth a (K, N) copy."""
    N, K = weight.shape
    return M * (N * K) ** 1.5 >= _TRANSPOSE_MIN_SCORE


_HALF_GEMV = os.environ.get("GEMS_LINEAR_HALF_GEMV", "1") == "1"


def _wide_gpu(device) -> bool:
    """gfx1151 (Radeon 8060S) only; one gate shared with the W4A16 tables."""
    from flag_gems.fused.w4a16_gemm import _wide_gpu as wide

    return wide(device)


def _half_gemv_config(N, K, device=None):
    """bf16/fp16 small-M GEMV tiles (GPU-time sweep on gfx1150, M=1):
    router 256x2048 11.7 -> 5.4 us, shared gate 1x2048 20 -> 2.7 us,
    lm_head 248320x2048 12.41 -> 12.16 ms vs the BLOCK_M-padded dot path."""
    if device is not None and _wide_gpu(device) and K > 2048:
        # gfx1151, Qwen4 hyper-connection down projections (HIP-graph GPU time,
        # M=1): 272x8192 41.2 -> 23.9 us (186 GB/s), 256x8192 41.9 -> 22.7 us.
        # The generic rule left 34 one-warp programs for 272 rows.
        return 8, 2048, 1, 8
    if device is not None and _wide_gpu(device) and K <= 512:
        # Short rows (Qwen4 hyper-connection up projection 8192x256):
        # 54.7 -> 22.8 us (184 GB/s); one-row programs starve on 512-byte rows.
        return 16, triton.next_power_of_2(K), 1, 4
    if device is not None and _wide_gpu(device) and K <= 2048:
        # gfx1151 sweep (runs/m5_sweep.py bf16, HIP-graph GPU time): whole-row
        # K tiles, 8 warps.  lm_head 248320x2048 5478 -> 4340 us (234 GB/s),
        # router 256x2048 21.3 -> 9.3 us.
        bk = triton.next_power_of_2(K)
        return (8 if N >= 65536 else 1), bk, 1, 8
    if N >= 65536:
        bn, bk, sk, nw = 8, 256, 1, 4
    elif N < 16:
        bn, bk, sk, nw = 16, 1024, 2, 4
    else:
        bn, bk, sk, nw = 8, 512, 1, 1
    bk = min(bk, triton.next_power_of_2(K))
    return bn, bk, sk, nw


def _linear_gemv(input_flat, weight, bias, M, K, N, cfg=None):
    """y = x @ W^T + b for small M, without any BLOCK_SIZE_M padding."""
    block_n, block_k, max_split, num_warps = cfg or (
        _GEMV_BLOCK_N,
        _GEMV_BLOCK_K,
        _GEMV_SPLIT_K,
        _GEMV_NUM_WARPS,
    )
    split_k = max(1, min(max_split, triton.cdiv(K, block_k)))
    k_chunk = triton.cdiv(K, split_k)

    output = torch.empty((M, N), device=input_flat.device, dtype=input_flat.dtype)
    grid_partial = (triton.cdiv(N, block_n), split_k)
    bias_arg = bias if bias is not None else weight
    if split_k == 1:
        # One split: store the output directly (saves the reduce launch,
        # ~2 us each; Qwen4 decode runs ~250 of these GEMVs per token).
        with torch_device_fn.device(input_flat.device):
            linear_gemv_kernel[grid_partial](
                input_flat,
                weight,
                output,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                weight.stride(0),
                weight.stride(1),
                output.stride(0),
                output.stride(1),
                0,
                k_chunk,
                bias_arg,
                _bias_stride(bias),
                BLOCK_SIZE_M=M,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=block_k,
                DIRECT=True,
                BIAS=bias is not None,
                num_warps=num_warps,
                num_stages=_GEMV_NUM_STAGES,
            )
        return output

    partial = torch.empty(
        (M, split_k, N), device=input_flat.device, dtype=torch.float32
    )
    grid_reduce = (triton.cdiv(N, block_n),)

    with torch_device_fn.device(input_flat.device):
        linear_gemv_kernel[grid_partial](
            input_flat,
            weight,
            partial,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            weight.stride(0),
            weight.stride(1),
            # partial is (M, split_k, N); the kernel wants (pm, pn, pk)
            partial.stride(0),
            partial.stride(2),
            partial.stride(1),
            k_chunk,
            bias_arg,
            0,
            BLOCK_SIZE_M=M,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            DIRECT=False,
            BIAS=False,
            num_warps=num_warps,
            num_stages=_GEMV_NUM_STAGES,
        )
        linear_gemv_reduce_kernel[grid_reduce](
            partial,
            bias if bias is not None else weight,
            output,
            M,
            N,
            partial.stride(0),
            partial.stride(2),
            partial.stride(1),
            output.stride(0),
            output.stride(1),
            _bias_stride(bias),
            split_k,
            BIAS=bias is not None,
            BLOCK_SIZE_N=block_n,
        )
    return output



@triton.jit
def _gemv_mrows_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                       HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    """bf16/fp16 GEMV for 1 <= M <= 4: each weight tile is read once for all M rows
    (linear_gemv_kernel loops over m and re-reads it)."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
    x_rows = x_ptr + offs_m[:, None] * stride_xm
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        mk = k < K
        w = tl.load(w_rows + k[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0).to(tl.float32)
        x = tl.load(x_rows + k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


_MROWS = os.environ.get("GEMS_LINEAR_MROWS", "1") == "1"


def _mrows_config(M, N, K, device):
    """gfx1151 cold-weight sweep (~/qwen4-fl/t4/opt/sweep_bf16_m2.txt): lm_head 248320x2048
    M=1 4330 -> 4116 us (247 GB/s), M=2 6780 -> 4136 us (the M>1 path took the tiled GEMM)."""
    if not (_MROWS and M <= 4 and _wide_gpu(device)):
        return None
    if N >= 65536 and K <= 4096:  # lm_head
        return (1 if M == 1 else 2), min(2048, triton.next_power_of_2(K)), 8
    if M >= 2 and N <= 512 and K >= 4096:  # HC down 272x8192: M=2 27.3 -> 22.4 us (M=1 already 21.7)
        return 2, 2048, 4
    return None


def _linear_gemv_mrows(x, weight, bias, M, K, N, cfg):
    bn, bk, nw = cfg
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _gemv_mrows_kernel[(triton.cdiv(N, bn),)](
            x, weight, bias if bias is not None else weight, y, M, N, K,
            x.stride(0), weight.stride(0), y.stride(0), HAS_BIAS=bias is not None,
            BLOCK_M=triton.next_power_of_2(M), BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=1)
    return y

def _wide_half_gemm_config(M, N, K):
    """gfx1151 bf16/fp16 tiles for M >= 128 (raw-kernel sweep, GPU time, Qwen4
    shapes). The libtuner list is NVIDIA's (3-6 stages; 64 KB LDS here) and its
    picks were 1.1-2.8x off these, e.g. M=1024: hyper-connection down 272x8192
    295 -> 181 us, up 8192x256 395 -> 288 us, indexer 640x2048 199 -> 115 us,
    router 256x2048 101 -> 59 us, PLE kv 10240x2048 2476 -> 1783 us."""
    if K <= 512:  # short reduction: output-write bound
        if M <= 512:
            return 128, 32, 64, 4, 2
        return (64, 128, 64, 8, 2) if M <= 2048 else (128, 128, 32, 8, 1)
    if N <= 512 and K >= 4096:  # few output columns, long K
        if M <= 512:
            return 64, 32, 64, 4, 2
        return (128, 32, 64, 4, 2) if M <= 2048 else (128, 128, 64, 8, 2)
    if M <= 512:
        return 64, 32, 64, 4, 2
    return (128, 64, 64, 8, 2) if M <= 2048 else (128, 128, 64, 8, 2)


@triton.jit
def _wide_gemm_kernel(a_ptr, w_ptr, bias_ptr, c_ptr, M, N, K, stride_am, stride_wn, stride_cm,
                      stride_bn, BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                      BK: tl.constexpr, GROUP_M: tl.constexpr, EVEN_K: tl.constexpr):
    """y = x @ W^T (+ b) for large M on wide AMD GPUs: grouped program order,
    unmasked K loop when K % BK == 0, wrapped (in-bounds) row/column loads."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    group_size = GROUP_M * num_pid_n
    first_m = (pid // group_size) * GROUP_M
    gm = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size) % gm
    pid_n = (pid % group_size) // gm
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)
    a_ptrs = a_ptr + ram[:, None].to(tl.int64) * stride_am + rk[None, :]
    w_ptrs = w_ptr + rbn[None, :].to(tl.int64) * stride_wn + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(w_ptrs)
        else:
            km = rk < K - k * BK
            a = tl.load(a_ptrs, mask=km[None, :], other=0.0)
            b = tl.load(w_ptrs, mask=km[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        w_ptrs += BK
    if BIAS:
        acc += tl.load(bias_ptr + rn * stride_bn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None].to(tl.int64) * stride_cm + rn[None, :],
             acc.to(c_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _wide_gemm_config(M, N, K):
    """gfx1151 sweep at M=16384 (Qwen4 HC/indexer/router/PLE shapes): equal to
    or faster than hipBLAS, 1.1-8.9x faster than linear_kernel."""
    if N >= 4096 and K >= 1024:
        return 128, 128, 64, 4, 2
    if N <= 256:
        return 64, 256, 64, 8, 1
    return 64, 128, 64, 8, 1


def _raw_linear_kernel():
    k = linear_kernel
    while not isinstance(k, triton.runtime.jit.JITFunction):
        k = k.fn
    return k


def _linear_dot(input_flat, weight, bias, M, N, K, device):
    if input_flat.dtype == torch.float32 and _may_transpose(weight, M):
        weight = _transpose_weight(weight)
        stride_wk, stride_wn = weight.stride(0), weight.stride(1)
    else:
        weight = weight.contiguous()
        stride_wk, stride_wn = weight.stride(1), weight.stride(0)

    output = torch.empty((M, N), device=device, dtype=input_flat.dtype)

    if (
        M >= 128
        and input_flat.dtype in (torch.float16, torch.bfloat16)
        and _wide_gpu(device)
    ):
        if (M >= 2048 or K <= 512) and input_flat.stride(1) == 1 and stride_wk == 1:
            bm, bn, bk, nw, ns = _wide_gemm_config(M, N, K)
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            with torch_device_fn.device(device):
                _wide_gemm_kernel[grid](
                    input_flat, weight, bias if bias is not None else weight, output,
                    M, N, K, input_flat.stride(0), stride_wn, output.stride(0),
                    _bias_stride(bias), BIAS=bias is not None, BM=bm, BN=bn, BK=bk,
                    GROUP_M=8, EVEN_K=K % bk == 0, num_warps=nw, num_stages=ns)
            return output
        bm, bn, bk, nw, ns = _wide_half_gemm_config(M, N, K)
        with torch_device_fn.device(device):
            _raw_linear_kernel()[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
                input_flat,
                weight,
                bias if bias is not None else weight,
                output,
                M,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                stride_wn,
                stride_wk,
                output.stride(0),
                output.stride(1),
                _bias_stride(bias),
                BIAS=bias is not None,
                BLOCK_SIZE_M=bm,
                BLOCK_SIZE_N=bn,
                BLOCK_SIZE_K=bk,
                num_warps=nw,
                num_stages=ns,
            )
        return output

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    with torch_device_fn.device(device):
        linear_kernel[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            stride_wn,
            stride_wk,
            output.stride(0),
            output.stride(1),
            _bias_stride(bias),
            BIAS=bias is not None,
        )
    return output


def linear(input, weight, bias=None):
    """
    Applies a linear transformation to the incoming data: y = xA^T + b

    Args:
        input: Input tensor of shape (*, in_features) where * means any number of
               additional dimensions, including none.
        weight: Weight tensor of shape (out_features, in_features)
        bias: Bias tensor of shape (out_features), optional

    Returns:
        Output tensor of shape (*, out_features)
    """
    logger.debug("GEMS LINEAR")

    if input.dim() == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    K = input.shape[-1]
    if weight.shape[1] != K:
        raise RuntimeError(f"weight {tuple(weight.shape)} is not an (N, {K}) matrix")
    N = weight.shape[0]
    input_flat = input.view(-1, K)
    M = input_flat.shape[0]

    mrows = (_mrows_config(M, N, K, input.device)
             if input.dtype in (torch.float16, torch.bfloat16) and weight.stride(1) == 1 else None)
    if mrows is not None:
        output = _linear_gemv_mrows(input_flat, weight, bias, M, K, N, mrows)
    elif input.dtype == torch.float32 and M <= _GEMV_MAX_M:
        output = _linear_gemv(input_flat, weight, bias, M, K, N)
    elif (
        _HALF_GEMV
        and input.dtype in (torch.float16, torch.bfloat16)
        # linear_gemv_kernel re-reads the weight once per row of M, so large
        # weights (lm_head) only take this path at M == 1.
        and (M == 1 or (M <= 4 and N < 65536))
        and weight.stride(1) == 1
    ):
        output = _linear_gemv(
            input_flat, weight, bias, M, K, N, _half_gemv_config(N, K, input.device)
        )
    else:
        output = _linear_dot(input_flat, weight, bias, M, N, K, input.device)

    output = output.view(*batch_dims, N)

    if single_1d:
        output = output.squeeze(0)

    return output
