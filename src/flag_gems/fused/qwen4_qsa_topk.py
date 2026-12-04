# SPDX-License-Identifier: Apache-2.0
"""Length-masked QSA top-k for Iluvatar single-stage FlagGems sorting."""

import triton
import triton.language as tl
from flag_gems.ops.topk import argsort


@triton.jit(do_not_specialize=["width", "row_stride", "out_stride"])
def _qsa_topk(
    scores,
    lengths,
    indices,
    width,
    row_stride,
    out_stride,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    length = tl.load(lengths + row)
    value = tl.load(
        scores + row * row_stride + col,
        mask=(col < width) & (col < length),
        other=-float("inf"),
    ).to(tl.float32)
    if WIDE:
        # The two-stage reference breaks ties first by chunk, then column.
        # Pack that order into a single sortable unsigned integer.
        value = tl.where(value == 0.0, 0.0, value)
        bits = value.to(tl.uint32, bitcast=True)
        sign = (bits >> 31) != 0
        high = tl.where(sign, ~bits, bits ^ 0x80000000).to(tl.uint64)
        low = 0xFFFFFFFF - col.to(tl.uint32)
        keys = (high << 32) | low.to(tl.uint64)
        ordered = tl.sort(keys, dim=0, descending=True)
        order = (0xFFFFFFFF - ordered.to(tl.uint32)).to(tl.int32)
    else:
        # Match the original single-stage sort network and its padding.
        src = tl.where(col < width, col, -2147483648).to(tl.int32)
        _, order = argsort(value, src, dim=0, descending=True)
    result = tl.where((col < length) & (col < width), order, -1)
    tl.store(indices + row * out_stride + col, result, mask=col < K)
    if BLOCK < K:
        tail = tl.arange(0, K)
        tl.store(indices + row * out_stride + tail, -1, mask=tail >= BLOCK)


def qwen4_qsa_topk(scores, lengths, out):
    """Write 512 compressed-block indices per row for 1..8192 contiguous score columns."""
    rows, width = scores.shape
    _qsa_topk[(rows,)](
        scores,
        lengths,
        out,
        width,
        scores.stride(0),
        out.stride(0),
        K=512,
        WIDE=width >= 4096,
        BLOCK=triton.next_power_of_2(width),
    )
