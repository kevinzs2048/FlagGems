# SPDX-License-Identifier: Apache-2.0
"""Use the existing pointwise kernels for the Qwen4 prefill GDN state mask."""

import torch

from flag_gems.ops.index_put import index_put_ as generic_index_put_
from flag_gems.ops.masked_fill import masked_fill_
from flag_gems.ops.where import where_inner


def index_put_(inp, indices, values, accumulate=False):
    mask = indices[0] if len(indices) == 1 else None
    if (
        not accumulate
        and mask is not None
        and mask.dtype == torch.bool
        and mask.device == inp.device
        and mask.shape == inp.shape[:1]
        and inp.shape[1:] == (32, 128, 128)
        and inp.is_contiguous()
        and inp.numel() > 0
        and inp.dtype in (torch.bfloat16, torch.float32)
        and values.ndim == 0
        and values.dtype == inp.dtype
        and not torch._C._is_alias_of(inp, mask)
        and not torch._C._is_alias_of(inp, values)
    ):
        row_mask = mask.reshape(-1, 1, 1, 1)
        if values.device.type == "cpu":
            return masked_fill_(inp, row_mask, values.item())
        if values.device == inp.device:
            return where_inner(row_mask, values, inp, out0=inp)
    return generic_index_put_(inp, indices, values, accumulate)
