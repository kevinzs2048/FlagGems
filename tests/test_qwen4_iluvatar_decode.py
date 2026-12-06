import pytest
import torch
import flag_gems

from flag_gems.fused.qwen4_qsa_decode_topk import qwen4_qsa_decode_topk
from flag_gems.fused.qwen4_w4a16_expert_dot import qwen4_expert_dot

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar", reason="MR-V100 decode specializations"
)


@pytest.mark.parametrize("length", [0, 1, 511, 512, 2000, 8192])
def test_qsa_decode_order(length):
    scores = (torch.arange(8448) % 29 - 14).float()
    scores[::97] = -float("inf")
    scores[8192:] = float("inf")
    indices = torch.full((1, 512), -1, dtype=torch.int32)
    expected = torch.argsort(scores[:length], descending=True, stable=True)[:512]
    indices[0, :expected.numel()] = expected.int()
    device = flag_gems.device
    result = torch.empty_like(indices, device=device)
    qwen4_qsa_decode_topk(scores.to(device)[None, :8192],
                          torch.tensor([length], dtype=torch.int32, device=device), result)
    assert torch.equal(indices, result.cpu())


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_expert_dot_group32(weighted, batch):
    # Unit scales and small integer activations make every reference sum exact in FP32.
    dev = flag_gems.device
    n, k = (2048, 512) if weighted else (1024, 2048)
    gen = torch.Generator().manual_seed(41)
    x = torch.randint(-2, 3, (batch * (8 if weighted else 1), k), generator=gen).to(torch.bfloat16)
    w = torch.randint(0, 256, (8, n, k // 2), dtype=torch.uint8, generator=gen)
    scale = torch.ones((8, n, k // 32), dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(8, generator=gen) for _ in range(batch)]).int()
    weights = torch.randint(1, 9, (batch, 8), generator=gen).float() / 32
    expected = []
    for route, expert in enumerate(ids.flatten().tolist()):
        packed = w[expert]
        dequant = torch.stack((packed & 15, packed >> 4), -1).reshape(n, k).float() - 8
        value = dequant @ x[route if weighted else route // 8].float()
        expected.append((value * weights.view(-1)[route] if weighted else value).bfloat16())
    result = torch.empty((batch * 8, n), device=dev, dtype=torch.bfloat16)
    bn, bk, warps = (64, 32, 4) if weighted else (32, 64, 2)
    qwen4_expert_dot(x.to(dev), w.to(dev), result, scale.to(dev), ids.to(dev),
                     weights.to(dev), 1 if weighted else 8, weighted, bn, bk, warps)
    assert torch.equal(torch.stack(expected), result.cpu())


@pytest.mark.parametrize("input_shape", [(2048,), (1, 2048), (1, 1, 2048)])
def test_single_token_shared_expert_gate(input_shape):
    import importlib

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(input_shape, generator=generator).bfloat16()
    w = torch.randn((1, 2048), generator=generator).bfloat16()
    expected = (x.double() @ w.double().T).float().bfloat16()
    actual = backend.linear(x.to(flag_gems.device), w.to(flag_gems.device)).cpu()
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("n,k", [(64, 2048), (272, 8192)])
def test_single_token_split_k_projection(n, k):
    import importlib

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    generator = torch.Generator().manual_seed(37)
    # Integer products keep the FP32 reference exact and exercise every K tile.
    x = torch.randint(-3, 4, (1, k), generator=generator).bfloat16()
    w = torch.randint(-3, 4, (n, k), generator=generator).bfloat16()
    expected = (x.double() @ w.double().T).bfloat16()
    actual = backend.linear(x.to(flag_gems.device), w.to(flag_gems.device)).cpu()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("strided", [False, True])
def test_two_token_bf16_linear(strided):
    import importlib

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    rng = torch.Generator().manual_seed(103)
    x = torch.randint(-2, 3, (1, 2, 4096), generator=rng).bfloat16()
    weight = torch.randint(-2, 3, (64, 2048), generator=rng).bfloat16()
    bias = torch.arange(64, dtype=torch.bfloat16)
    host = x[..., ::2] if strided else x[..., :2048].contiguous()
    device_x = x.to(flag_gems.device)[..., ::2] if strided else host.to(flag_gems.device)
    expected = (host.double() @ weight.double().T + bias.double()).bfloat16()
    actual = backend.linear(device_x, weight.to(flag_gems.device), bias.to(flag_gems.device))
    assert torch.equal(actual.cpu(), expected)



@pytest.mark.parametrize("batch", [2, 3, 4])
@pytest.mark.parametrize("n,k", [(1, 2048), (64, 2048), (272, 8192)])
def test_small_batch_decode_projection(batch, n, k):
    import importlib

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    rng = torch.Generator().manual_seed(123)
    x = torch.randint(-2, 3, (batch, k), generator=rng).bfloat16()
    weight = torch.randint(-2, 3, (n, k), generator=rng).bfloat16()
    expected = (x.double() @ weight.double().T).bfloat16()
    result = backend.linear(x.to(flag_gems.device), weight.to(flag_gems.device)).cpu()
    assert torch.equal(result, expected)


@pytest.mark.parametrize("rows,n,mr_v100,projection,pad", [
    (1, 64, True, True, False), (4, 64, True, True, False),
    (3, 256, True, False, True), (3, 192, True, False, False),
    (3, 64, False, False, False), (8, 64, True, False, False),
    (16, 64, True, False, False),
])
def test_mr_v100_decode_dispatch(rows, n, mr_v100, projection, pad, monkeypatch):
    import importlib
    from unittest.mock import Mock

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    monkeypatch.setattr(backend, "_is_mr_v100", lambda device: mr_v100)
    project = Mock(wraps=backend.qwen4_decode_projection)
    pad_input = Mock(wraps=backend.constant_pad_nd)
    monkeypatch.setattr(backend, "qwen4_decode_projection", project)
    monkeypatch.setattr(backend, "constant_pad_nd", pad_input)
    x = torch.ones((rows, 2048), dtype=torch.bfloat16, device=flag_gems.device)
    w = torch.ones((n, 2048), dtype=x.dtype, device=x.device)
    result = backend.linear(x, w)
    assert project.called == projection
    assert pad_input.called == pad
    assert torch.equal(result, torch.full_like(result, 2048))


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [8192, 8448])
def test_qsa_decode_tail_and_strides(rows, width):
    rng = torch.Generator().manual_seed(618)
    scores = torch.randint(-5, 6, (rows, width + 32), generator=rng).float()
    scores[:, 8191:width] = float("inf")
    scores[:, 17:200:3] = -float("inf")
    scores[:, 211:250:2] = -0.0
    device = flag_gems.device
    logits = scores.to(device)[:, :width]
    storage = torch.full((rows, 514), -23, dtype=torch.int32, device=device)
    bounds = [0, 511, 512, 513, 8191, 8192, 8193, 8447, 8448]
    for offset in range(len(bounds)):
        sizes = [min(width, bounds[(offset+i) % len(bounds)]) for i in range(rows)]
        lengths = torch.tensor([[n, -37] for n in sizes], device=device)[:, 0]
        qwen4_qsa_decode_topk(logits, lengths, storage[:, 1:513])
        actual = storage.cpu()
        for row, size in enumerate(sizes):
            expected = torch.full((514,), -1, dtype=torch.int32)
            expected[[0, -1]] = -23
            count = min(size, 512)
            expected[1:1+count] = torch.argsort(scores[row, :size], descending=True, stable=True)[:count]
            assert torch.equal(actual[row], expected), (rows, width, row, size)


@pytest.mark.parametrize("rows,width", [(512,4096),(2045,4608),(2046,8192),(2047,8256),(2048,8192)])
def test_qsa_prefill_stable_wide(rows, width):
    from flag_gems.fused.qwen4_qsa_decode_topk import qwen4_qsa_prefill_topk

    rng = torch.Generator().manual_seed(822)
    host = torch.randint(-20,21,(rows,width+4),generator=rng,dtype=torch.int16).float()
    host[:,width-3:width] = float("inf")
    data = host.to(flag_gems.device)[:, :width]
    sizes = torch.randint(0,width+1,(rows,),generator=rng)
    sizes[:5] = torch.tensor([0,1,511,512,width])
    result = torch.full((rows,514),-42,dtype=torch.int32,device=data.device)
    qwen4_qsa_prefill_topk(data,sizes.to(data.device),result[:,1:513])
    actual=result.cpu()
    assert torch.all(actual[:,0]==-42) and torch.all(actual[:,-1]==-42)
    # Check every row, including independently chosen valid lengths.
    for row, size in enumerate(sizes.tolist()):
        n=min(size,512)
        idx=torch.argsort(host[row,:size],descending=True,stable=True)[:n].int()
        assert torch.equal(actual[row,1:1+n],idx)
        assert torch.all(actual[row,1+n:513] == -1)


@pytest.mark.parametrize("n,k", [
    (256, 2048), (256, 8192), (640, 2048),
    (1024, 2048), (2048, 512), (2048, 4096),
])
def test_b1_linear_tiles_match_generic(n, k, monkeypatch):
    import importlib

    backend = importlib.import_module("flag_gems.runtime.backend._iluvatar.ops.linear")
    generator = torch.Generator().manual_seed(720)
    weight = torch.randn((n, k), generator=generator).bfloat16().to(flag_gems.device)
    x = torch.randn((1, 1, k), generator=generator).bfloat16().to(flag_gems.device)
    with monkeypatch.context() as generic:
        generic.setattr(backend, "_is_mr_v100", lambda device: False)
        expected = backend.linear(x, weight)
    actual = backend.linear(x, weight)
    assert actual.shape == (1, 1, n)
    assert torch.equal(actual, expected)


@pytest.fixture(scope="module")
def mr100_fragment_bitcode(tmp_path_factory):
    import os
    import subprocess
    from pathlib import Path

    from flag_gems.runtime.backend._iluvatar.fused import qwen4_w4a16_staged

    source = Path(qwen4_w4a16_staged.__file__).with_name("qwen4_w4a16_fragment.cu")
    corex = Path(os.environ.get("COREX_HOME", "/usr/local/corex"))
    target = tmp_path_factory.mktemp("mr100_w4") / "fragment.bc"
    subprocess.run([
        str(corex / "bin/clang++"), "-x", "ivcore", f"--cuda-path={corex}",
        "--cuda-device-only", "-O3", "-std=c++17", "-emit-llvm", "-c",
        str(source), "-o", str(target),
    ], check=True)
    return str(target)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_staged_expert_matches_triton(weighted, id_dtype, mr100_fragment_bitcode, monkeypatch):
    import importlib

    from flag_gems.runtime.backend._iluvatar.fused.qwen4_w4a16_staged import qwen4_expert_staged

    dev = flag_gems.device
    n, k = (2048, 512) if weighted else (1024, 2048)
    routes = [0, 3, 11, 47, 127, 173, 219, 255]
    rng = torch.Generator().manual_seed(1247)
    w = torch.empty((256, n, k // 2), device=dev, dtype=torch.uint8)
    scales = torch.empty((256, n, k // 32), device=dev, dtype=torch.bfloat16)
    for expert in routes:
        w[expert].copy_(torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=rng))
        scales[expert].copy_(torch.rand((n, k // 32), generator=rng).bfloat16())
    x = torch.randn((8 if weighted else 1, k), generator=rng).bfloat16().to(dev)
    ids = torch.tensor([routes], dtype=id_dtype, device=dev)
    weights = torch.rand((1, 8), generator=rng).to(dev)
    reference = torch.empty((8, n), device=dev, dtype=torch.bfloat16)
    actual = torch.empty_like(reference)
    tile = (64, 32, 4) if weighted else (32, 64, 2)
    args = (scales, ids, weights, 1 if weighted else 8, weighted, *tile)
    qwen4_expert_dot(x, w, reference, *args)
    fallback = importlib.import_module("flag_gems.fused.qwen4_w4a16_expert_dot")
    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Expected Triton-linked expert dispatch")
    monkeypatch.setattr(fallback, "qwen4_expert_dot", unexpected_fallback)
    qwen4_expert_staged(x, w, actual, *args, bitcode=mr100_fragment_bitcode)
    assert torch.equal(actual, reference)
