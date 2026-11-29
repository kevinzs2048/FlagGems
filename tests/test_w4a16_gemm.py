import pytest
import torch

import flag_gems
from flag_gems.fused.w4a16_gemm import w4a16_gemm

device = flag_gems.device


def _ref(x, w_q, w_s, group):
    """Dequantize uint4b8 ([N, K//8] int32, nibble i of word = k*8+i) and matmul."""
    N, KW = w_q.shape
    shifts = torch.arange(0, 32, 4, device=w_q.device, dtype=torch.int32)
    q = ((w_q[:, :, None] >> shifts) & 0xF).reshape(N, KW * 8).float() - 8.0
    w = q * w_s.float().repeat_interleave(group, dim=1)
    return x.float() @ w.t()


def _inputs(M, N, K, group, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn(M, K, device=device, generator=g) * 0.1).to(torch.bfloat16)
    w_q = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32,
                        device=device, generator=g)
    w_s = (torch.rand(N, K // group, device=device, generator=g) * 1e-2).to(torch.bfloat16)
    return x, w_q, w_s


# (M, N, K): decode GEMV, small/medium M, and the large-M wide-RDNA rules
SHAPES = [(1, 2048, 2048), (8, 1024, 2048), (300, 2048, 4096), (1000, 2048, 512),
          (4096, 2048, 4096), (4096, 12288, 2048), (8192, 1024, 2048), (2048, 64, 2048)]


@pytest.mark.w4a16_gemm
@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("group", [32, 128])
def test_w4a16_gemm_accuracy(M, N, K, group):
    x, w_q, w_s = _inputs(M, N, K, group)
    y = w4a16_gemm(x, w_q, w_s, group).float()
    ref = _ref(x, w_q, w_s, group)
    err = (y - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert err <= 2e-2 * scale + 1e-3, (err, scale)


@pytest.mark.w4a16_gemm
@pytest.mark.parametrize("M,N,K", [(1000, 2048, 512), (4096, 2048, 4096),
                                   (4096, 12288, 2048), (8192, 1024, 2048)])
def test_w4a16_gemm_large_m_tiles_bit_identical(M, N, K, monkeypatch):
    """The wide-RDNA large-M tiles keep the K loop order of the M=1024 table."""
    x, w_q, w_s = _inputs(M, N, K, 128)
    monkeypatch.setenv("FLAGGEMS_W4A16_WIDE_LARGE_M", "1")
    a = w4a16_gemm(x, w_q, w_s, 128)
    monkeypatch.setenv("FLAGGEMS_W4A16_WIDE_LARGE_M", "0")
    b = w4a16_gemm(x, w_q, w_s, 128)
    assert torch.equal(a, b)
