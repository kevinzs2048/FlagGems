# SPDX-License-Identifier: Apache-2.0
"""Exact, index-stable QSA selection for small-batch Iluvatar decode."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_score(value):
    bits = tl.where(value == 0, 0.0, value).to(tl.uint32, bitcast=True)
    return tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)


@triton.jit
def _select_qsa_indices(
    Scores, Length, Out, SCORE_ROW: tl.constexpr, LENGTH_ROW: tl.constexpr,
    OUT_ROW: tl.constexpr, COLUMNS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
):
    row = tl.program_id(0)
    Scores += row * SCORE_ROW
    Length += row * LENGTH_ROW
    Out += row * OUT_ROW
    col = tl.arange(0, WIDTH)
    length = tl.minimum(tl.load(Length).to(tl.int32), COLUMNS)
    valid = col < length
    if length <= K:
        first = tl.arange(0, K)
        tl.store(Out + first, tl.where(first < length, first, -1))
    else:
        key = _ordered_score(tl.load(Scores + col, mask=valid, other=0.0))
        active = valid
        rank = tl.full((), K, tl.int32)
        cutoff = tl.full((), 0, tl.uint32)
        bins = tl.arange(0, 256)
        for s in tl.static_range(4):
            shift = 24 - 8 * s
            digit = ((key >> shift) & 255).to(tl.int32)
            # Inactive lanes enter bucket zero. Counts ABOVE every bucket,
            # including zero, depend only on active lanes.
            counts = tl.histogram(tl.where(active, digit, 0), 256)
            at_or_above = tl.sum(counts, 0) - tl.cumsum(counts, 0) + counts
            pivot = tl.max(tl.where(at_or_above >= rank, bins, 0), 0)
            rank -= tl.sum(tl.where(bins > pivot, counts, 0), 0)
            cutoff |= pivot.to(tl.uint32) << shift
            active = active & (digit == pivot)
        greater = valid & (key > cutoff)
        equal = valid & (key == cutoff)
        count = tl.sum(greater.to(tl.int32), 0)
        equal_rank = tl.cumsum(equal.to(tl.int32), 0)
        keep = greater | (equal & (equal_rank <= K - count))
        offset = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(Out + offset, col, mask=keep)


@triton.jit
def _order_qsa_indices(Scores, Out, SCORE_ROW: tl.constexpr, OUT_ROW: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    Scores += row * SCORE_ROW
    Out += row * OUT_ROW
    slot = tl.arange(0, K)
    idx = tl.load(Out + slot)
    key = _ordered_score(tl.load(Scores + idx, mask=idx >= 0, other=0.0))
    packed = (key.to(tl.uint64) << 32) | (0xffffffff - idx.to(tl.uint32)).to(tl.uint64)
    sorted_keys = tl.sort(tl.where(idx >= 0, packed, 0), descending=True)
    ordered = (0xffffffff - sorted_keys.to(tl.uint32)).to(tl.int32)
    tl.store(Out + slot, ordered)


def qwen4_qsa_decode_topk(scores, lengths, out):
    """Select 512 indices per row, including the tail beyond column 8191."""
    if scores.ndim != 2:
        raise ValueError("Expected a matrix of FP32 QSA scores")
    rows, columns = scores.shape
    if not (
        1 <= rows <= 4 and columns in (8192, 8448)
        and scores.stride(1) == 1 and scores.dtype == torch.float32
        and out.shape == (rows, 512) and out.stride(1) == 1 and out.dtype == torch.int32
        and lengths.numel() == rows and lengths.dtype in (torch.int32, torch.int64)
        and scores.device == out.device == lengths.device
    ):
        raise ValueError("Unsupported QSA decode score, length, or output layout")
    _launch_topk(scores, lengths, out)


def qwen4_qsa_prefill_topk(scores, lengths, out):
    """Select stable compressed blocks for large MR-V100 prefill chunks."""
    rows, columns = scores.shape
    if not (
        512 <= rows <= 2048 and 4096 <= columns <= 8256 and columns % 64 == 0
        and scores.stride(1) == 1 and scores.dtype == torch.float32
        and lengths.shape == (rows,) and lengths.dtype in (torch.int32, torch.int64)
        and out.shape == (rows, 512) and out.stride(1) == 1 and out.stride(0) >= 512
        and out.dtype == torch.int32 and scores.device == out.device == lengths.device
    ):
        raise ValueError("Unsupported QSA prefill score, length, or output layout")
    _launch_topk(scores, lengths, out)


def _launch_topk(scores, lengths, out):
    rows, columns = scores.shape
    lengths = lengths.reshape(rows)
    _select_qsa_indices[(rows,)](
        scores, lengths, out, scores.stride(0), lengths.stride(0), out.stride(0),
        COLUMNS=columns, WIDTH=triton.next_power_of_2(columns), K=512, num_warps=8,
    )
    _order_qsa_indices[(rows,)](scores, out, scores.stride(0), out.stride(0), K=512, num_warps=4)
