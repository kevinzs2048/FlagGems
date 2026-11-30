import pytest
import torch

import flag_gems
from flag_gems.fused.w8a16_gemm import unpack_uint8b128, w8a16_gemm

device = flag_gems.device


def _inputs(M, N, K, group, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn(M, K, device=device, generator=g) * 0.1).to(torch.bfloat16)
    w = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device, generator=g)
    s = (torch.rand(N, K // group, device=device, generator=g) * 1e-2).to(torch.bfloat16)
    return x, w, s


def _ref(x, w, s, group):
    wd = (w.float() * s.float().repeat_interleave(group, dim=1)).to(x.dtype)
    return x.float() @ wd.float().t()


SHAPES = [(1, 12288, 2048), (1, 2048, 4096), (1, 64, 2048), (4, 9216, 2048),
          (8, 2048, 4096), (300, 12288, 2048), (2000, 2048, 4096), (17, 64, 2048)]


@pytest.mark.w8a16_gemm
@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w8a16_gemm_accuracy(M, N, K, group, with_bias):
    x, w, s = _inputs(M, N, K, group)
    bias = (torch.randn(N, device=device) * 0.1).to(torch.bfloat16) if with_bias else None
    y = w8a16_gemm(x, w, s, group, bias).float()
    ref = _ref(x, w, s, group)
    if bias is not None:
        ref = ref + bias.float()
    err = (y - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert err <= 1e-2 * scale + 1e-3, (err, scale)


@pytest.mark.w8a16_gemm
def test_unpack_uint8b128():
    q = torch.randint(0, 256, (64, 256), dtype=torch.int32, device=device)  # stored values
    packed = (q.view(64, 64, 4) << (torch.arange(4, device=device, dtype=torch.int32) * 8)).sum(
        -1, dtype=torch.int32)
    w = unpack_uint8b128(packed)
    assert w.dtype == torch.int8 and w.shape == (64, 256)
    assert torch.equal(w.int(), q - 128)
