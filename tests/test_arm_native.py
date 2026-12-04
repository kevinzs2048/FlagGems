# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional Arm native/TLE operators, independent numerical and state oracles."""

import ctypes
import inspect
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"},
    reason="requires AArch64",
)


@pytest.fixture(scope="module")
def native():
    from flag_gems.runtime.backend._arm.fused import arm_native_ops

    backend = (
        Path(__file__).resolve().parents[1]
        / "src/flag_gems/runtime/backend/_arm/tle_raw/lib"
    )
    if not os.environ.get("FLAGGEMS_ARM_NATIVE_LIBRARY") and not list(
        backend.glob("libflag_gems_arm_native.*")
    ):
        if os.environ.get("FLAGGEMS_ARM_REQUIRE_NATIVE_TESTS") == "1":
            pytest.fail("Strict Arm test job requires a built native library")
        pytest.skip("build FLAGGEMS_BUILD_ARM_KAI=ON")
    return arm_native_ops


@pytest.fixture
def raw(native):
    if os.environ.get("FLAGGEMS_ARM_REQUIRE_NATIVE_TESTS") == "1":
        from triton.language.extra.cpu import tle_ops as ops
    else:
        ops = pytest.importorskip("triton.language.extra.cpu.tle_ops")
    if "result_dtype" not in inspect.signature(ops.raw_call).parameters:
        if os.environ.get("FLAGGEMS_ARM_REQUIRE_NATIVE_TESTS") == "1":
            pytest.fail("Strict Arm test job requires the scalar CPU Raw compiler")
        pytest.skip("requires CPU scalar native-call support with void results")
    native("gdn", raw=True)
    return native


def _a8(x):
    low = torch.minimum(x.amin(-1), torch.zeros(x.shape[0]))
    high = torch.maximum(x.amax(-1), torch.zeros(x.shape[0]))
    multiplier = torch.where(
        high == low, 1.0, torch.div(torch.full_like(low, 255.0), high - low)
    )
    use_min = -128.0 + low * multiplier + 127.0 + high * multiplier > 0
    zp = (
        torch.where(use_min, -128.0 - low * multiplier, 127.0 - high * multiplier)
        .clamp(-128, 127)
        .round()
    )
    scaled = x * multiplier[:, None]
    code = (scaled.sign() * (scaled.abs() + 0.5).floor() + zp[:, None]).clamp(-128, 127)
    return code - zp[:, None], torch.div(torch.ones_like(multiplier), multiplier)


@pytest.mark.parametrize(
    "rows,n,k", [(1, 64, 128), (3, 64, 128), (16, 384, 1024), (512, 128, 1024)]
)
@pytest.mark.parametrize("i8mm", ["0", "1"])
def test_arm_standalone_w8_quantization(native, raw, monkeypatch, rows, n, k, i8mm):
    ops = native("w8a8", raw=True)
    if not hasattr(ops, "implementation") or ops.implementation() != "standalone-neon":
        pytest.skip("requires ARM_STANDALONE build")
    monkeypatch.setenv("FLAGGEMS_STANDALONE_PREFILL_I8MM", i8mm)
    torch.manual_seed(781 + rows)
    x = torch.randn(rows, k).bfloat16().float()
    if rows > 1:
        x[0].zero_()
    w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scales = torch.rand(n) * 0.01 + 0.001
    q, sx = _a8(x)
    expected = (q.double() @ w.double().T).float() * (sx[:, None] * scales[None, :])
    packed = ops.pack(w, scales, False)
    out = ops.linear(x, packed, n, False, 32, 128)
    torch.testing.assert_close(out, expected, rtol=2e-5, atol=2e-5)
    assert torch.equal(out, native("w8a8").linear(x, packed, n, False, 32, 128))
    from flag_gems.runtime.backend._arm.fused.w8a8_standalone_triton import (
        linear_triton,
    )

    torch.testing.assert_close(
        linear_triton(x, packed, n), expected, rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize("backend", ["native", "raw"])
def test_arm_gdn_inference_abi(native, raw, monkeypatch, backend):
    from flag_gems.runtime.backend._arm.gdn import inference

    torch.manual_seed(417)
    monkeypatch.setenv("FLAGGEMS_ARM_GDN_BACKEND", backend)
    q = torch.randn(1, 3, 2, 32, dtype=torch.bfloat16) * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(1, 3, 4, 16, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(1, 3, 4)
    beta = torch.rand(1, 3, 4)
    initial = torch.randn(2, 4, 16, 32) * 0.01
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_PREFILL", "0")
    expected, expected_state = inference.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, initial.clone(), True, cu_seqlens=starts
    )
    operation = inference._native_ops().gdn_prefill
    calls = []

    def observed_prefill(*args):
        calls.append(True)
        return operation(*args)

    monkeypatch.setattr(
        inference, "_native_ops", lambda: SimpleNamespace(gdn_prefill=observed_prefill)
    )
    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_PREFILL", "1")
    state = initial.clone()
    output, final = inference.torch_chunk_gated_delta_rule(
        q, k, v, g, beta, state, True, cu_seqlens=starts
    )
    assert len(calls) == 1, "Enabled case must execute the real native/Raw operator"
    torch.testing.assert_close(output, expected, rtol=0.01, atol=0.001)
    torch.testing.assert_close(final, expected_state, rtol=2e-5, atol=2e-6)
    assert final.data_ptr() == state.data_ptr()


def test_arm_gdn_inference_initial_state_optional(monkeypatch):
    from flag_gems.runtime.backend._arm.gdn import inference

    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_PREFILL", "0")
    q = torch.zeros(1, 2, 1, 32, dtype=torch.bfloat16)
    v = torch.ones(1, 2, 1, 16, dtype=torch.bfloat16)
    output, state = inference.torch_chunk_gated_delta_rule(
        q, q, v, torch.zeros(1, 2, 1), torch.ones(1, 2, 1), None, True
    )
    assert torch.count_nonzero(output) == 0
    assert state.dtype == torch.float32 and state.shape == (1, 1, 16, 32)


def test_arm_gdn_noninplace_decode_preserves_input_state(native, monkeypatch):
    from flag_gems.runtime.backend._arm.gdn import inference

    torch.manual_seed(173)
    q = torch.randn(1, 1, 2, 32, dtype=torch.bfloat16) * 0.1
    k = torch.randn_like(q)
    v = torch.randn(1, 1, 4, 16, dtype=torch.bfloat16)
    initial = torch.randn(2, 4, 16, 32) * 0.01
    args = (
        torch.zeros(4),
        torch.randn(1, 4),
        torch.randn(1, 4),
        torch.zeros(4),
        q,
        k,
        v,
    )
    indices = torch.tensor([1], dtype=torch.int32)
    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_DECODE", "0")
    expected, expected_state = inference.torch_fused_sigmoid_gating_delta_rule_update(
        *args,
        initial_state=initial.clone(),
        inplace_final_state=False,
        ssm_state_indices=indices,
    )
    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_DECODE", "1")
    state = initial.clone()
    actual, final = inference.torch_fused_sigmoid_gating_delta_rule_update(
        *args, initial_state=state, inplace_final_state=False, ssm_state_indices=indices
    )
    assert torch.equal(state, initial)
    assert final.data_ptr() != state.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(final, expected_state, rtol=0, atol=0)


def test_arm_online_w8_chunk_packing(native):
    from flag_gems.runtime.backend._arm.fused.w8a8_prepare import prepare_w8a8_weight

    torch.manual_seed(731)
    weight = torch.randn(20, 64, dtype=torch.bfloat16)
    weight[0].zero_()
    values = weight.float()
    scales = (values.abs().amax(-1) / 127).clamp_min(1e-8)
    codes = (values / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
    expected = native("w8a8").pack(codes, scales, False)
    for rows in (4, 8, 1024):
        assert torch.equal(prepare_w8a8_weight(weight, chunk_rows=rows), expected)
    with pytest.raises(ValueError, match="finite"):
        prepare_w8a8_weight(torch.full_like(weight, float("nan")))


@pytest.mark.parametrize("hidden", [128, 1024, 2048])
@pytest.mark.parametrize("rows", [0, 1, 16, 512])
@pytest.mark.parametrize("fused", [False, True])
def test_prepared_gemma_matches_native(native, hidden, rows, fused):
    from flag_gems.runtime.backend._arm.fused.gemma_norm import prepare_gemma_triton

    ops = prepare_gemma_triton()
    assert prepare_gemma_triton() is ops
    # Offset views must not inherit alignment assumptions from warmup tensors.
    x = torch.randn(rows * hidden + 1, dtype=torch.bfloat16)[1:].view(rows, hidden)
    weight = torch.randn(hidden + 1, dtype=torch.bfloat16)[1:]
    residual = torch.randn_like(x)
    if fused:
        expected, expected_state = x.clone(), residual.clone()
        ops.gemma_fused_add_rmsnorm(expected, expected_state, weight, 1e-6)
        actual = torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
        state = torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
        actual.copy_(x)
        state.copy_(residual)
        ops.gemma_fused_add_rmsnorm.triton(actual, state, weight, 1e-6)
        assert torch.equal(actual, expected) and torch.equal(state, expected_state)
    else:
        expected = ops.gemma_rmsnorm(x, weight, 1e-6)
        assert torch.equal(ops.gemma_rmsnorm.triton(x, weight, 1e-6), expected)


def test_prepared_gemma_rejects_unsupported_contracts(native):
    from flag_gems.runtime.backend._arm.fused.gemma_norm import prepare_gemma_triton

    ops = prepare_gemma_triton()
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    w = torch.zeros(128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="epsilon"):
        ops.gemma_rmsnorm.triton(x, w, 1e-5)
    with pytest.raises(RuntimeError, match="BF16"):
        ops.gemma_rmsnorm.triton(x.float(), w, 1e-6)


@pytest.mark.parametrize("rows", [1, 16, 512])
@pytest.mark.parametrize("hidden", [13, 128, 1024, 2048])
@pytest.mark.parametrize("fused", [False, True])
def test_arm_gemma_norm_forward_and_raw(native, raw, rows, hidden, fused):
    torch.manual_seed(282 + rows + hidden)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    source = (x + residual).float() if fused else x.float()
    expected = (
        source
        * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6)
        * (weight.float() + 1.0)
    )
    ops, r = native("gdn"), native("gdn", raw=True)
    if fused:
        actual = x.clone()
        state = residual.clone()
        ops.gemma_fused_add_rmsnorm(actual, state, weight, 1e-6)
        other = x.clone()
        other_state = residual.clone()
        r.gemma_fused_add_rmsnorm(other, other_state, weight, 1e-6)
        assert torch.equal(state, x + residual)
        assert torch.equal(state, other_state)
    else:
        actual = ops.gemma_rmsnorm(x, weight, 1e-6)
        other = r.gemma_rmsnorm(x, weight, 1e-6)
    assert torch.equal(actual, other)
    torch.testing.assert_close(actual.float(), expected, rtol=0.01, atol=0.01)


@pytest.mark.parametrize("rows", [1, 3, 16, 127, 512])
@pytest.mark.parametrize("n,split", [(128, 0), (128, 64), (128, 128), (640, 0)])
def test_arm_g32_linear_and_raw(native, raw, rows, n, split, monkeypatch):
    torch.manual_seed(276 + rows)
    ops = native("w4a8_g32")
    k = 96
    x = torch.randn(rows, k)
    w = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    scale = (0.01 + torch.rand(n, k // 32) * 0.02).bfloat16()
    try:
        packed = ops.pack(w, scale, split)[0]
    except RuntimeError as error:
        if split and "ISA is unavailable" in str(error):
            pytest.skip("SME2 unavailable")
        raise
    q, sx = _a8(x)
    accum = torch.einsum(
        "mgk,ngk->mng", q.reshape(rows, -1, 32), w.float().reshape(n, -1, 32)
    )
    expected = (accum * scale.float()[None]).sum(-1) * sx[:, None]
    args = [x, packed, n, split, 8 if n == 640 else 4, 2]
    out = ops.linear(*args)
    torch.testing.assert_close(out, expected, rtol=2e-4, atol=2e-5)
    assert torch.equal(out, native("w4a8_g32", raw=True).linear(*args))

    if split == 0:
        original_threads = torch.get_num_threads()
        try:
            for count in (1, 2):
                torch.set_num_threads(count)
                auto_args = [*args[:4], 0, args[5]]
                assert torch.equal(out, ops.linear(*auto_args))
                assert torch.equal(
                    out, native("w4a8_g32", raw=True).linear(*auto_args)
                )
        finally:
            torch.set_num_threads(original_threads)

    if split:
        canonical = ops.pack(w, scale, 0)[0]
        before = canonical.clone()
        shared_args = [x, canonical, *args[2:], True]
        assert torch.equal(out, ops.linear(*shared_args))
        assert torch.equal(out, native("w4a8_g32", raw=True).linear(*shared_args))
        assert torch.equal(before, canonical)

    if 0 < split < n and platform.system() == "Darwin":
        monkeypatch.setenv("FLAGGEMS_ARM_APPLE_18CPU_CLUSTER_POLICY", "1")
        cluster_args = [*args[:-1], -1]
        assert torch.equal(out, ops.linear(*cluster_args))
        assert torch.equal(out, native("w4a8_g32", raw=True).linear(*cluster_args))


@pytest.mark.parametrize("rows", [32, 512])
@pytest.mark.parametrize(
    "n,k,split", [(8704, 2048, 4352), (16384, 2048, 8192), (2048, 8192, 1024)]
)
def test_arm_g32_shared_rhs_model_shapes(native, raw, rows, n, k, split):
    torch.manual_seed(419 + rows)
    ops = native("w4a8_g32")
    x = torch.randn(rows, k)
    weight = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    scales = (0.001 + torch.rand(n, k // 32) * 0.02).bfloat16()
    canonical = ops.pack(weight, scales, 0)[0]
    try:
        mixed = ops.pack(weight, scales, split)[0]
    except RuntimeError as error:
        if "ISA is unavailable" in str(error):
            pytest.skip("SME2 unavailable")
        raise
    expected = ops.linear(x, mixed, n, split, 8, 2)
    assert torch.equal(expected, ops.linear(x, canonical, n, split, 8, 2, True))
    assert torch.equal(
        expected,
        native("w4a8_g32", raw=True).linear(x, canonical, n, split, 8, 2, True),
    )


@pytest.mark.parametrize("actual_limit", [1, 2])
def test_arm_reduced_team_subprocess(native, raw, actual_limit):
    # OpenMP reads this limit when its runtime initializes. Run the existing
    # independent numerical tests in a fresh process, including explicit
    # SME/Neon partitioning where available.
    # Convolution also covers empty sequences, tails and cache updates when
    # its static OpenMP loop receives fewer workers than requested.
    environment = dict(os.environ)
    environment["OMP_THREAD_LIMIT"] = str(actual_limit)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join(map(str, sys.path))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            str(Path(__file__).resolve()),
            "-k",
            (
                "g32_linear_and_raw or conv_prefill_state_and_empty_ranges "
                "or conv_update_triton_state_and_tail or moe_prefill_preselected"
            ),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("rows,n,k", [(1, 17, 96), (3, 17, 96), (16, 64, 128)])
@pytest.mark.parametrize("sme", [False, True])
def test_arm_w8_tail_and_quantization(native, raw, rows, n, k, sme):
    torch.manual_seed(976 + rows)
    ops = native("w8a8")
    x = torch.randn(rows, k)
    x[0].zero_()
    w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scales = torch.rand(n) * 0.02 + 0.001
    try:
        packed = ops.pack(w, scales, sme)
    except RuntimeError as error:
        if sme and "ISA is unavailable" in str(error):
            pytest.skip("SME2 unavailable")
        raise
    q, sx = _a8(x)
    expected = (q @ w.float().t()) * sx[:, None] * scales[None]
    args = [x, packed, n, sme, 32, 128]
    out = ops.linear(*args)
    torch.testing.assert_close(out, expected, rtol=2e-4, atol=2e-5)
    assert torch.equal(out, native("w8a8", raw=True).linear(*args))


@pytest.mark.parametrize("sme", [False, True])
def test_arm_w8_small_tile_team_and_partial_column(native, raw, sme):
    torch.manual_seed(9714)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        rows, n, k = 7, 530, 96
        x = torch.randn(rows, k)
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        scales = torch.rand(n) * 0.02 + 0.001
        ops = native("w8a8")
        try:
            packed = ops.pack(w, scales, sme)
        except RuntimeError as error:
            if sme and "ISA is unavailable" in str(error):
                pytest.skip("SME2 unavailable")
            raise
        q, sx = _a8(x)
        expected = (q @ w.float().t()) * sx[:, None] * scales[None]
        args = [x, packed, n, sme, 32, 128]
        value = ops.linear(*args)
        torch.testing.assert_close(value, expected, rtol=2e-4, atol=2e-5)
        assert torch.equal(value, native("w8a8", raw=True).linear(*args))
        assert torch.get_num_threads() == 8
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("rows", [0, 1, 7, 16])
@pytest.mark.parametrize("silu", [False, True])
def test_arm_conv_prefill_state_and_empty_ranges(native, monkeypatch, rows, silu):
    from flag_gems.runtime.backend._arm.gdn import gdn_conv1d_prefill_triton

    torch.manual_seed(29 + rows)
    dim = 127
    x = torch.randn(rows, dim, dtype=torch.bfloat16).t()
    initial = torch.randn(3, dim, 5, dtype=torch.bfloat16)
    state = initial.clone()
    weight = torch.randn(dim, 4, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16)
    starts = torch.tensor([99, 0, 0, rows], dtype=torch.int32)[1:]
    slots = torch.tensor([99, 2, 0], dtype=torch.int32)[1:]
    flags = torch.tensor([False, False, True])[1:]
    expected_state = initial.clone()
    expected_state[2, :, :3].zero_()
    history = initial[0, :, :3].float()
    expected = torch.empty_like(x)
    for token in range(rows):
        value = x[:, token].float()
        result = bias.float() + history[:, 0] * weight[:, 0].float()
        result = result + history[:, 1] * weight[:, 1].float()
        result = result + history[:, 2] * weight[:, 2].float()
        result = result + value * weight[:, 3].float()
        expected[:, token] = torch.nn.functional.silu(result) if silu else result
        history = torch.cat([history[:, 1:], value[:, None]], -1)
    expected_state[0, :, :3] = history
    out = gdn_conv1d_prefill_triton(x, state, weight, bias, starts, slots, flags, silu)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.016)
    assert torch.equal(state, expected_state)
    # Unselected slots and speculative rollback history must remain unchanged.
    assert torch.equal(state[1], initial[1])
    assert torch.equal(state[:, :, 3:], initial[:, :, 3:])
    if silu:
        from flag_gems.runtime.backend._arm.gdn.inference import torch_causal_conv1d_fn

        for use_triton in ("0", "1"):
            monkeypatch.setenv("FLAGGEMS_GDN_CONV_PREFILL_TRITON", use_triton)
            bridge_state = initial.clone()
            bridged = torch_causal_conv1d_fn(
                x,
                weight,
                bias,
                bridge_state,
                starts,
                slots,
                flags,
            )
            torch.testing.assert_close(bridged, expected, rtol=0.01, atol=0.016)
            assert torch.equal(bridge_state, expected_state)


@pytest.mark.parametrize("backend", ["native", "raw", "triton"])
@pytest.mark.parametrize("invalid", ["empty", "strided", "coverage", "dtype", "rank"])
def test_arm_conv_prefill_rejects_invalid_metadata(native, raw, invalid, backend):
    x = torch.zeros(8, 1, dtype=torch.bfloat16)
    state = torch.zeros(1, 8, 3, dtype=torch.bfloat16)
    weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    starts = torch.tensor([0, 1], dtype=torch.int32)
    if invalid == "empty":
        starts = starts[:1]
    elif invalid == "strided":
        starts = torch.tensor([0, 99, 1, 99], dtype=torch.int32)[::2]
    elif invalid == "coverage":
        starts = torch.tensor([0, 0], dtype=torch.int32)
    elif invalid == "dtype":
        starts = starts.float()
    else:
        starts = starts.unsqueeze(0)
    if backend == "triton":
        from flag_gems.runtime.backend._arm.gdn import gdn_conv1d_prefill_triton

        operation = gdn_conv1d_prefill_triton
    else:
        operation = native("gdn", raw=backend == "raw").gdn_conv1d_prefill
    with pytest.raises(RuntimeError, match="GDN conv prefill"):
        operation(
            x,
            state,
            weight,
            None,
            starts,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([False]),
            True,
        )


@pytest.mark.parametrize("rows", [0, 1, 3, 16])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("backend", ["native", "raw", "triton"])
def test_arm_conv_update_triton_state_and_tail(
    native, raw, rows, silu, has_bias, backend
):
    from flag_gems.runtime.backend._arm.gdn import gdn_conv1d_update_triton

    torch.manual_seed(721 + rows)
    dim = 127
    # Offset views exercise unaligned pointers as well as positive strides.
    x = torch.randn(rows, dim * 2 + 1, dtype=torch.bfloat16)[:, 1::2]
    original = torch.randn(rows + 2, dim, 6, dtype=torch.bfloat16)
    state = original.clone()[:, :, 1::2]
    weight = torch.randn(dim, 8, dtype=torch.bfloat16)[:, 1::2]
    bias = torch.randn(dim * 2 + 1, dtype=torch.bfloat16)[1::2] if has_bias else None
    slots = torch.full((rows * 2 + 1,), 99, dtype=torch.int32)[1::2]
    slots.copy_(torch.arange(rows, 0, -1, dtype=torch.int32))
    expected_state = original[:, :, 1::2].clone()
    expected = torch.empty_like(x)
    for token, slot in enumerate(slots):
        history = expected_state[slot].float()
        result = history[:, 0] * weight[:, 0].float()
        if bias is not None:
            result = bias.float() + result
        result = result + history[:, 1] * weight[:, 1].float()
        result = result + history[:, 2] * weight[:, 2].float()
        result = result + x[token].float() * weight[:, 3].float()
        expected[token] = torch.nn.functional.silu(result) if silu else result
        expected_state[slot, :, :2] = expected_state[slot, :, 1:].clone()
        expected_state[slot, :, 2] = x[token]
    untouched = x.clone()
    operation = (
        gdn_conv1d_update_triton
        if backend == "triton"
        else native("gdn", raw=backend == "raw").gdn_conv1d_update
    )
    out = operation(x, state, weight, bias, slots, silu)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.016)
    assert torch.equal(state, expected_state)
    assert torch.equal(x, untouched)
    assert torch.equal(state[0], original[0, :, 1::2])
    assert torch.equal(state[-1], original[-1, :, 1::2])


@pytest.mark.parametrize("logits_mode", ["ties", "skewed"])
@pytest.mark.parametrize("rows,experts", [(1, 8), (7, 8), (32, 8), (128, 64)])
@pytest.mark.parametrize("renormalize", [False, True])
def test_arm_moe_router_ties_and_fusion(
    native, raw, monkeypatch, rows, experts, renormalize, logits_mode
):
    torch.manual_seed(911 + rows)
    h, inter, top = 128, 64, 3

    def pack(n, k):
        w = torch.randint(-8, 8, (n, k), dtype=torch.int8) + 8
        codes = (w[:, ::2] | (w[:, 1::2] << 4)).byte()
        scale = (0.001 + torch.rand(n, k // 32) * 0.01).bfloat16()
        return torch.ops.aten._dyn_quant_pack_4bit_weight(codes, scale, None, 32, k, n)

    w1 = torch.stack([pack(2 * inter, h) for _ in range(experts)])
    w2 = torch.stack([pack(h, inter) for _ in range(experts)])
    x = torch.randn(rows, h, dtype=torch.bfloat16)
    logits = torch.zeros(rows, experts, dtype=torch.bfloat16)
    if logits_mode == "skewed":
        # Each token selects different experts with unequal gate weights.
        logits = (
            torch.stack(
                [torch.arange(experts).roll(token % experts) for token in range(rows)]
            ).bfloat16()
            * 0.5
        )
    values, indices = logits.topk(top, sorted=False)
    gates = (
        values.softmax(-1)
        if renormalize
        else (values - logits.logsumexp(-1, keepdim=True)).exp()
    ).float()
    expected = torch.zeros(rows, h)
    for token in range(rows):
        for route in indices[token].argsort():
            expert = indices[token, route]
            gu = torch.ops.aten._dyn_quant_matmul_4bit(
                x[token : token + 1].float(), w1[expert], 32, h, inter * 2
            )
            act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
            value = torch.ops.aten._dyn_quant_matmul_4bit(act, w2[expert], 32, inter, h)
            expected[token] += value[0] * gates[token, route]
    args = [x, logits, w1, w2, h, inter, top, renormalize]
    ops = native("moe")
    out = ops.moe_fused(*args)
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0.02, atol=0.001)
    assert torch.equal(out, native("moe", raw=True).moe_fused(*args))
    torch.testing.assert_close(out, ops.moe(*args), rtol=0.02, atol=0.001)

    for name in (
        "moe_prefill_routed",
        "moe_prefill_fused",
        "moe_prefill_adaptive",
        "moe_prefill_balanced",
    ):
        value = getattr(native("w4a8_g32"), name)(*args)
        torch.testing.assert_close(value, expected.bfloat16(), rtol=0.02, atol=0.001)
        assert torch.equal(value, getattr(native("w4a8_g32", raw=True), name)(*args))
    if rows == 1:
        monkeypatch.setenv("FLAGGEMS_ARM_MOE_DECODE_THREADS", "2")
        for name in ("moe_decode_routed", "moe_decode_fused"):
            value = getattr(native("w4a8_g32"), name)(*args)
            torch.testing.assert_close(
                value, expected.bfloat16(), rtol=0.02, atol=0.001
            )
            assert torch.equal(
                value, getattr(native("w4a8_g32", raw=True), name)(*args)
            )


@pytest.mark.parametrize("rows,experts,top", [(2, 8, 3), (33, 16, 8), (512, 160, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_arm_moe_prefill_preselected(native, raw, rows, experts, top, dtype):
    torch.manual_seed(1305 + rows)
    h, inter = 64, 32

    def pack(n, k):
        weight = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        codes = weight[:, ::2] | (weight[:, 1::2] << 4)
        scales = (torch.rand(n, k // 32) * 0.01 + 0.001).bfloat16()
        return torch.ops.aten._dyn_quant_pack_4bit_weight(codes, scales, None, 32, k, n)

    w1 = torch.stack([pack(2 * inter, h) for _ in range(experts)])
    w2 = torch.stack([pack(h, inter) for _ in range(experts)])
    x = torch.randn(rows, h, dtype=dtype)
    scores = torch.randn(rows, experts).sigmoid()
    ids = (scores + torch.linspace(-0.2, 0.2, experts)).topk(top, sorted=False).indices
    gates = scores.gather(1, ids)
    gates = (gates / gates.sum(-1, keepdim=True)).contiguous()
    expected = torch.zeros(rows, h)
    for expert in range(experts):
        token, slot = (ids == expert).nonzero(as_tuple=True)
        if not token.numel():
            continue
        gu = torch.ops.aten._dyn_quant_matmul_4bit(
            x.float()[token], w1[expert], 32, h, 2 * inter
        )
        act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        value = torch.ops.aten._dyn_quant_matmul_4bit(act, w2[expert], 32, inter, h)
        expected.index_add_(0, token, value * gates[token, slot, None])
    args = [x, ids, gates, w1, w2, h, inter, 32]
    actual = native("w4a8_g32").moe_prefill(*args)
    torch.testing.assert_close(actual, expected.to(dtype), rtol=0.01, atol=0.001)
    assert torch.equal(actual, native("w4a8_g32", raw=True).moe_prefill(*args))
    invalid = ids.clone()
    invalid[0, 0] = experts
    with pytest.raises(RuntimeError, match="Expert ID out of range"):
        native("w4a8_g32").moe_prefill(x, invalid, gates, w1, w2, h, inter, 32)
    if rows == 2:
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fake_args = [torch.empty(t.shape, dtype=t.dtype) for t in args[:5]]
            for operation in (
                torch.ops.flag_gems_arm_g32.moe_prefill.default,
                torch.ops.flag_gems_arm_g32.moe_prefill.raw,
            ):
                fake_output = operation(*fake_args, h, inter, 32)
                assert fake_output.shape == x.shape and fake_output.dtype == dtype


def test_arm_router_gemv_ordered(native, raw):
    generator = torch.Generator().manual_seed(2716)
    x = torch.randn(1, 37, generator=generator)
    w = torch.randn(11, 37, generator=generator)
    expected = torch.zeros(1, 11)
    for k in range(x.shape[1]):
        expected += x[:, k] * w[:, k]
    for path in (native("w4a8_g32"), native("w4a8_g32", raw=True)):
        assert torch.equal(path.router_gemv_ordered(x, w), expected)
        with pytest.raises(RuntimeError, match="contiguous CPU FP32"):
            path.router_gemv_ordered(x, w.t())


def test_arm_raw_errors_do_not_poison_entry(native, raw):
    ops = native("w8a8", raw=True)
    with pytest.raises(RuntimeError, match="Expected contiguous FP32"):
        ops.linear(
            torch.ones(1, 32, dtype=torch.bfloat16),
            torch.empty(1, dtype=torch.uint8),
            8,
            False,
            32,
            128,
        )
    w = torch.zeros(8, 32, dtype=torch.int8)
    scales = torch.ones(8)
    packed = native("w8a8").pack(w, scales, False)
    assert torch.equal(
        ops.linear(torch.ones(1, 32), packed, 8, False, 32, 128), torch.zeros(1, 8)
    )

    # Bypass the host shape guard to exercise status writes through the actual
    # compiled void Raw entry, including recovery after a native error.
    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    silu_a8_raw.initialize_silu_a8_raw()
    _, compiled, library = silu_a8_raw._owners[:3]
    gate_up = torch.zeros(1, 64)
    for scalar in (False, True):
        name = compiled.metadata.single_program_name if scalar else compiled.name
        entry = getattr(library, name)
        entry.restype = ctypes.c_int32 if scalar else None
        entry.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int32] * 4
        if not scalar:
            entry.argtypes += [ctypes.POINTER(ctypes.c_int32)] + [ctypes.c_int32] * 6
        output = torch.full((40,), 165, dtype=torch.uint8)
        status = ctypes.c_int32(123)

        def call(k, output=output, scalar=scalar, status=status, entry=entry):
            args = [gate_up.data_ptr(), output.data_ptr(), 1, 64, k, 1]
            if scalar:
                status.value = entry(*args)
            else:
                entry(*args, ctypes.byref(status), 0, 0, 0, 1, 1, 1)

        call(31)
        assert status.value == -1
        assert torch.all(output == 165)
        call(32)
        assert status.value == 0
        assert torch.equal(output, torch.ops.flag_gems_arm_silu_native.pack(gate_up, 1))


def test_arm_silu_raw_rejects_old_single_program_abi(native, raw, monkeypatch):
    from types import SimpleNamespace

    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    silu_a8_raw.initialize_silu_a8_raw()
    _, compiled, _ = silu_a8_raw._owners[:3]
    stale = SimpleNamespace(
        name=compiled.name,
        metadata_group=compiled.metadata_group,
        metadata=SimpleNamespace(
            single_program_name=compiled.metadata.single_program_name
        ),
    )
    monkeypatch.setattr(silu_a8_raw, "_owners", None)
    monkeypatch.setattr(
        silu_a8_raw._silu_a8_raw_kernel, "warmup", lambda *a, **kw: stale
    )
    with pytest.raises(RuntimeError, match="scalar return"):
        silu_a8_raw.initialize_silu_a8_raw()
    assert silu_a8_raw._owners is None


def test_arm_silu_raw_uninitialized_entry_errors(native, raw):
    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    silu_a8_raw.initialize_silu_a8_raw()
    library, _, _, variants = silu_a8_raw._owners
    reset = library.flag_gems_arm_register_silu_raw_kernel
    reset.argtypes = [ctypes.c_uint64]
    reset.restype = None
    register = library.flag_gems_arm_register_silu_raw_variant
    register.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
    register.restype = None
    reset(0)
    try:
        for rows, mr in ((1, 1), (1, 4), (4, 4)):
            with pytest.raises(RuntimeError, match="Initialize"):
                torch.ops.flag_gems_arm_silu_native.pack_raw.default(
                    torch.zeros(rows, 64), mr
                )
    finally:
        if len(variants) == 1:
            reset(variants[0][3])
        else:
            for mr, _, _, pointer in variants:
                register(mr, pointer)
    assert torch.equal(
        silu_a8_raw.silu_mul_a8_pack_raw(torch.zeros(1, 64), 4),
        torch.ops.flag_gems_arm_silu_native.pack(torch.zeros(1, 64), 4),
    )


def test_arm_silu_raw_rejects_native_abi_mismatch(native, raw, monkeypatch):
    import importlib
    from types import SimpleNamespace

    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    module = importlib.import_module(
        "flag_gems.runtime.backend._arm.tle_raw.silu_mul_a8_pack_native"
    )
    monkeypatch.setattr(silu_a8_raw, "_owners", None)
    monkeypatch.setattr(
        module,
        "_global_native_library",
        SimpleNamespace(flag_gems_arm_silu_raw_abi_version=lambda: 0),
    )
    with pytest.raises(RuntimeError, match="incompatible Raw ABI"):
        silu_a8_raw.initialize_silu_a8_raw()
    assert silu_a8_raw._owners is None


def test_arm_silu_raw_concurrent_initialization(native, raw, monkeypatch):
    import importlib
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    module = importlib.import_module(
        "flag_gems.runtime.backend._arm.tle_raw.silu_mul_a8_pack_native"
    )
    silu_a8_raw.initialize_silu_a8_raw()
    entered, release, second_started, second_done = (Event() for _ in range(4))
    real_register = module._global_native_library.flag_gems_arm_register_silu_raw_kernel

    real_variant = module._global_native_library.flag_gems_arm_register_silu_raw_variant

    def delayed_register(*args):
        entered.set()
        assert release.wait(10), "registration was not released"
        (real_register if len(args) == 1 else real_variant)(*args)

    real_version = module._global_native_library.flag_gems_arm_silu_raw_abi_version

    class DelayedLibrary:
        flag_gems_arm_silu_raw_abi_version = staticmethod(real_version)
        flag_gems_arm_register_silu_raw_kernel = staticmethod(delayed_register)
        flag_gems_arm_register_silu_raw_variant = staticmethod(delayed_register)

    monkeypatch.setattr(module, "_global_native_library", DelayedLibrary())
    monkeypatch.setattr(silu_a8_raw, "_owners", None)

    def second_initialize():
        second_started.set()
        silu_a8_raw.initialize_silu_a8_raw()
        second_done.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(silu_a8_raw.initialize_silu_a8_raw)
        try:
            assert entered.wait(10)
            second = pool.submit(second_initialize)
            assert second_started.wait(10)
            assert not second_done.wait(0.05), "readiness published before registration"
        finally:
            release.set()
        first.result(timeout=10)
        second.result(timeout=10)
    value = torch.randn(1, 64)
    assert torch.equal(
        silu_a8_raw.silu_mul_a8_pack_raw(value, 1),
        module.silu_mul_a8_pack_native(value, 1),
    )


def _gdn_step(q, k, v, state, decay, beta, normalize):
    q, k, v = q.float(), k.float(), v.float()
    if normalize:
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q = q / q.shape[-1] ** 0.5
    q = q.repeat_interleave(v.shape[0] // q.shape[0], 0)
    k = k.repeat_interleave(v.shape[0] // k.shape[0], 0)
    decayed = state * decay[:, None, None]
    predicted = (decayed * k[:, None, :]).sum(-1)
    delta = (v - predicted) * beta[:, None]
    updated = decayed + k[:, None, :] * delta[:, :, None]
    return (updated * q[:, None, :]).sum(-1).bfloat16(), updated


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "gates", "parameters", "metadata"])
def test_arm_gdn_recurrence_and_prefill(native, raw, normalize, layout):
    torch.manual_seed(470)
    tokens, kh, vh, kd, vd = 3, 2, 4, 32, 16
    q = torch.randn(1, tokens, kh, kd, dtype=torch.bfloat16) * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(1, tokens, vh, vd, dtype=torch.bfloat16) * 0.1
    original = torch.randn(3, vh, vd, kd) * 0.01
    al = torch.randn(vh) * 0.1
    a = torch.randn(tokens, vh, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    dt = torch.randn(vh, dtype=torch.bfloat16) * 0.1
    g = -al.exp() * torch.nn.functional.softplus(a.float() + dt.float())
    beta = b.float().sigmoid()
    # Decode visits independent slots; prefill visits two sequences, with an
    # empty final sequence. Their references exercise different state ownership.
    indices = torch.tensor([2, 0, 1], dtype=torch.int32)

    def strided_copy(tensor):
        storage = torch.full(
            (*tensor.shape[:-1], tensor.shape[-1] * 2 + 1),
            99,
            dtype=tensor.dtype,
        )
        view = storage[..., 1::2]
        view.copy_(tensor)
        return view

    if layout == "gates":
        a, b = strided_copy(a), strided_copy(b)
    elif layout == "parameters":
        al, dt = strided_copy(al), strided_copy(dt)
    elif layout == "metadata":
        indices = strided_copy(indices)
    expected_state = original.clone()
    expected = torch.empty_like(v)
    for token, slot in enumerate(indices):
        expected[0, token], expected_state[slot] = _gdn_step(
            q[0, token],
            k[0, token],
            v[0, token],
            expected_state[slot],
            g[token].exp(),
            beta[token],
            normalize,
        )
    state = original.clone()
    args = [al, a, b, dt, q, k, v, state, indices, normalize]
    out = native("gdn").gdn_decode(*args)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.001)
    torch.testing.assert_close(state, expected_state, rtol=2e-5, atol=2e-6)
    state.copy_(original)
    assert torch.equal(out, native("gdn", raw=True).gdn_decode(*args))
    torch.testing.assert_close(state, expected_state, rtol=2e-5, atol=2e-6)

    starts = torch.tensor([0, 1, tokens, tokens], dtype=torch.int32)
    if layout == "metadata":
        starts = strided_copy(starts)
    expected_state = original.clone()
    for slot in range(3):
        for token in range(starts[slot], starts[slot + 1]):
            expected[0, token], expected_state[slot] = _gdn_step(
                q[0, token],
                k[0, token],
                v[0, token],
                expected_state[slot],
                g[token].exp(),
                beta[token],
                normalize,
            )
    state.copy_(original)
    args = [q, k, v, g.unsqueeze(0), beta.unsqueeze(0), state, starts, normalize]
    out = native("gdn").gdn_prefill(*args)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.001)
    torch.testing.assert_close(state, expected_state, rtol=2e-5, atol=2e-6)
    state.copy_(original)
    assert torch.equal(out, native("gdn", raw=True).gdn_prefill(*args))
    assert torch.equal(state[2], original[2])


@pytest.mark.parametrize("sigmoid", [False, True])
def test_arm_gdn_gated_norm_tail(native, raw, sigmoid):
    torch.manual_seed(441)
    x = torch.randn(7, 19, dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.randn(19, dtype=torch.bfloat16)
    act = gate.float().sigmoid()
    if not sigmoid:
        act = gate.float() * act
    expected = (
        x.float()
        * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        * weight.float()
        * act
    ).bfloat16()
    args = [x, weight, gate, 1e-6, sigmoid]
    out = native("gdn").gdn_rmsnorm_gated(*args)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.001)
    assert torch.equal(out, native("gdn", raw=True).gdn_rmsnorm_gated(*args))


@pytest.mark.parametrize("gate", [None, "silu", "sigmoid"])
@pytest.mark.parametrize("persistent", [False, True])
def test_arm_gdn_packed_output_and_state(native, raw, monkeypatch, gate, persistent):
    monkeypatch.setenv("FLAGGEMS_GDN_NATIVE_PERSISTENT_DECODE", str(int(persistent)))
    torch.manual_seed(816)
    kh, vh, kd, vd = 2, 4, 32, 16
    dim = kh * kd * 2 + vh * vd
    x = torch.randn(1, dim, dtype=torch.bfloat16) * 0.1
    untouched = x.clone()
    cs0 = torch.randn(2, dim, 3, dtype=torch.bfloat16) * 0.1
    rs0 = torch.randn(2, vh, vd, kd) * 0.01
    cw = torch.randn(dim, 4, dtype=torch.bfloat16) * 0.1
    cb = torch.randn(dim, dtype=torch.bfloat16) * 0.1
    a = torch.randn(1, vh, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    al, dt = torch.zeros(vh), torch.zeros(vh, dtype=torch.bfloat16)
    index = torch.tensor([1], dtype=torch.int32)
    cs, rs = cs0.clone(), rs0.clone()
    # Independent Torch equations: do not build the oracle from the same
    # native conv/recurrence/norm components that the fused path calls.
    history = cs[1].float()
    conv = cb.float() + history[:, 0] * cw[:, 0].float()
    conv = conv + history[:, 1] * cw[:, 1].float()
    conv = conv + history[:, 2] * cw[:, 2].float()
    conv = conv + x[0].float() * cw[:, 3].float()
    mixed = torch.nn.functional.silu(conv).bfloat16().unsqueeze(0)
    cs[1, :, :2] = cs0[1, :, 1:]
    cs[1, :, 2] = x[0]
    q, k, v = mixed.split([kh * kd, kh * kd, vh * vd], -1)
    expected, next_state = _gdn_step(
        q.view(kh, kd),
        k.view(kh, kd),
        v.view(vh, vd),
        rs[1],
        (-al.exp() * torch.nn.functional.softplus(a[0].float() + dt.float())).exp(),
        b[0].float().sigmoid(),
        True,
    )
    expected = expected.view(1, vh, vd)
    rs[1] = next_state
    z = torch.randn_like(expected)
    weight = torch.randn(vd, dtype=torch.bfloat16)
    if gate is not None:
        activation = z.float().sigmoid()
        if gate == "silu":
            activation = z.float() * activation
        values = expected.float()
        expected = (
            values
            * (values.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            * weight.float()
            * activation
        ).bfloat16()
    expected_cs, expected_rs = cs.clone(), rs.clone()
    output = (
        torch.empty(1, vh, vd * 2, dtype=torch.bfloat16)[:, :, ::2]
        if gate is None and persistent
        else torch.empty_like(expected)
    )
    for is_raw in (False, True):
        cs.copy_(cs0)
        rs.copy_(rs0)
        args = [x, a, b, al, dt, cs, cw, cb, rs, index]
        if gate is None:
            native("gdn", raw=is_raw).gdn_packed_decode(*args, output, True)
        else:
            native("gdn", raw=is_raw).gdn_packed_decode_norm(
                *args, z, weight, 1e-6, gate == "sigmoid", output, True
            )
        torch.testing.assert_close(output, expected, rtol=0.01, atol=0.001)
        assert torch.equal(cs, expected_cs)
        torch.testing.assert_close(rs, expected_rs, rtol=2e-5, atol=2e-6)
        assert torch.equal(x, untouched)
        assert torch.equal(rs[0], rs0[0])


@pytest.mark.parametrize(
    "rows,mr", [(0, 1), (1, 1), (1, 4), (2, 4), (3, 4), (7, 4), (16, 4)]
)
def test_arm_silu_a8_rounding_and_row_stride(native, raw, rows, mr):
    from flag_gems.runtime.backend._arm.fused import (
        silu_mul_a8_pack_native,
        silu_mul_a8_pack_raw,
    )

    if not os.environ.get("FLAGGEMS_ARM_SILU_LIBRARY"):
        pytest.skip("build the optional Arm SiLU packing library")
    torch.manual_seed(554)
    k = 96
    # The prepared entry is also used for views whose base is not 16-byte
    # aligned. The odd row stride exercises every FP32 alignment class.
    gu = torch.randn(rows, 2 * k + 17)[:, 3 : 2 * k + 3]
    if rows:
        # Exercise the external SLEEF fallback as well as the inline polynomial.
        gu[0, :8] = torch.tensor([-100.0, -81.0, -80.0, 0.0, 80.0, 81.0, 100.0, 0.5])
    packed = silu_mul_a8_pack_native(gu, mr)
    assert torch.equal(packed, silu_mul_a8_pack_raw(gu, mr))
    if not rows:
        assert packed.numel() == 0
        return
    activation = torch.nn.functional.silu(gu[:, :k]) * gu[:, k:]
    low = torch.minimum(activation.amin(-1), torch.zeros(rows))
    high = torch.maximum(activation.amax(-1), torch.zeros(rows))
    multiplier = torch.where(high == low, 1.0, 255.0 / (high - low))
    use_min = -128.0 + low * multiplier + 127.0 + high * multiplier > 0
    zp = (
        torch.where(use_min, -128.0 - low * multiplier, 127.0 - high * multiplier)
        .clamp(-128, 127)
        .round()
        .int()
    )
    code = (
        ((activation * multiplier[:, None]).round().int() + zp[:, None])
        .clamp(-128, 127)
        .to(torch.int8)
    )
    panels = packed.reshape(-1, mr * (k + 8))
    actual = (
        panels[:, : mr * k]
        .contiguous()
        .view(torch.int8)
        .reshape(-1, k // 8, mr, 8)
        .permute(0, 2, 1, 3)
        .reshape(-1, k)[:rows]
    )
    assert torch.equal(actual, code)
    offsets = (
        panels[:, mr * k : mr * (k + 4)].contiguous().view(torch.int32).flatten()[:rows]
    )
    assert torch.equal(offsets, -zp)
    scales = panels[:, mr * (k + 4) :].contiguous().view(torch.float32).flatten()[:rows]
    torch.testing.assert_close(scales, 1.0 / multiplier, rtol=1e-6, atol=0)

    padded_codes = (
        panels[:, : mr * k]
        .contiguous()
        .view(torch.int8)
        .reshape(-1, k // 8, mr, 8)
        .permute(0, 2, 1, 3)
        .reshape(-1, k)[rows:]
    )
    padded_offsets = (
        panels[:, mr * k : mr * (k + 4)].contiguous().view(torch.int32).flatten()[rows:]
    )
    padded_scales = (
        panels[:, mr * (k + 4) :].contiguous().view(torch.float32).flatten()[rows:]
    )
    assert torch.all(padded_codes == 127)
    assert torch.all(padded_offsets == -127)
    assert torch.all(padded_scales == 1)


def test_arm_prepared_entries_do_not_assume_dummy_pointer_alignment(native, raw):
    from flag_gems.runtime.backend._arm.gdn import conv_prefill
    from flag_gems.runtime.backend._arm.tle_raw import native_raw, silu_a8_raw

    silu_a8_raw.initialize_silu_a8_raw()
    conv_prefill.prepare_conv_prefill(native_raw._owners[0], 127)
    compiled = [native_raw._owners[2]]
    compiled.extend(entry[1] for entry in native_raw._owners[4])
    compiled.extend(entry[1] for entry in silu_a8_raw._owners[3])
    for entry in compiled:
        assert "triton_cpu.raw_call" in entry.asm["ttcir"]
    compiled.extend(entry[1] for entry in conv_prefill._kernel_owners.values())
    for entry in compiled:
        # C++ launches these entries with real views and stack descriptors;
        # dummy warmup Tensor alignment is not part of their C ABI contract.
        assert "tt.divisibility" not in entry.asm["ttir"]


def test_arm_silu_boundary_leaf_ownership(native, raw):
    # The composite library is loaded by raw first. A boundary-only bitcode
    # call must still resolve the standalone library's arithmetic body.
    from flag_gems.runtime.backend._arm.tle_raw import silu_a8_raw

    silu_a8_raw.initialize_silu_a8_raw()
    owner = silu_a8_raw._owners[0]
    leaf = owner.flag_gems_arm_silu_standalone_leaf
    address = ctypes.cast(leaf, ctypes.c_void_p).value
    global_leaf = ctypes.CDLL(None).flag_gems_arm_silu_standalone_leaf
    assert ctypes.cast(global_leaf, ctypes.c_void_p).value == address
    if sys.platform.startswith("linux"):
        original = owner.flag_gems_arm_silu_mul_a8_pack
        assert ctypes.cast(original, ctypes.c_void_p).value == address
    leaf.restype = ctypes.c_int32
    leaf.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int32] * 4
    torch.manual_seed(7319)
    for rows in (1, 3):
        x = torch.randn(rows, 137)[:, 1:129]
        for mr in (1, 4):
            expected = torch.ops.flag_gems_arm_silu_native.pack.default(x, mr)
            output = torch.empty_like(expected)
            assert leaf(x.data_ptr(), output.data_ptr(), rows, 137, 64, mr) == 0
            assert torch.equal(output, expected)
            assert torch.equal(silu_a8_raw.silu_mul_a8_pack_raw(x, mr), expected)
            output.fill_(165)
            assert leaf(x.data_ptr(), output.data_ptr(), rows, 137, 63, mr) == -1
            assert torch.all(output == 165)


@pytest.mark.parametrize("invalid", ["dtype", "stride", "device"])
def test_arm_standalone_triton_rejects_invalid_packed(invalid):
    from flag_gems.runtime.backend._arm.fused.w8a8_standalone_triton import (
        linear_triton,
    )

    x = torch.zeros((1, 32), dtype=torch.float32)
    size = 4 * 32 + 48
    if invalid == "dtype":
        packed = torch.zeros(size, dtype=torch.float32)
    elif invalid == "stride":
        packed = torch.zeros(size * 2, dtype=torch.uint8)[::2]
    else:
        packed = torch.empty(size, dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="contiguous CPU uint8"):
        linear_triton(x, packed, 4)


@pytest.mark.parametrize("backend", ["native", "raw"])
def test_arm_w8_fake_schema_and_compile(native, raw, backend):
    ops = native("w8a8", raw=backend == "raw")
    x = torch.randn((3, 128), dtype=torch.float32)
    weight = torch.randint(-127, 128, (64, 128), dtype=torch.int8)
    packed = ops.pack(weight, torch.ones(64), False)
    operation = ops.linear
    if backend == "native":
        operation = operation.default
    args = (x, packed, 64, False, 32, 128)
    torch.library.opcheck(operation, args)
    compiled = torch.compile(
        lambda a, b: operation(a, b, 64, False, 32, 128),
        backend="aot_eager",
        fullgraph=True,
    )
    assert torch.equal(compiled(x, packed), operation(*args))


def test_arm_silu_metadata_registration_stays_out_of_compute(native, raw, monkeypatch):
    from flag_gems.runtime.backend._arm.tle_raw import meta, silu_a8_raw
    from flag_gems.runtime.backend._arm.tle_raw.silu_mul_a8_pack_native import (
        silu_mul_a8_pack_native,
    )

    x = torch.randn(1, 128)
    expected = silu_mul_a8_pack_native(x)
    assert torch.equal(silu_a8_raw.silu_mul_a8_pack_raw(x), expected)

    def unexpected_registration():
        raise AssertionError("Fake registration must finish before compute")

    monkeypatch.setattr(meta, "register_arm_fake_kernels", unexpected_registration)
    assert torch.equal(silu_mul_a8_pack_native(x), expected)
    assert torch.equal(silu_a8_raw.silu_mul_a8_pack_raw(x), expected)


def test_arm_gdn_fake_mutation_schema(native):
    from torch._subclasses.fake_tensor import FakeTensorMode

    native("gdn")
    with FakeTensorMode():
        x = torch.empty((3, 128), dtype=torch.bfloat16)
        weight = torch.empty(128, dtype=torch.bfloat16)
        result = torch.ops.flag_gems_arm_gdn.gemma_rmsnorm(x, weight, 1e-6)
        assert result.shape == x.shape and result.dtype == x.dtype
        residual = torch.empty_like(x)
        assert (
            torch.ops.flag_gems_arm_gdn.gemma_fused_add_rmsnorm(
                x, residual, weight, 1e-6
            )
            is None
        )


@pytest.fixture(scope="module")
def arm_bf16_elementwise():
    suffix = "dylib" if sys.platform == "darwin" else "so"
    default = (
        Path(__file__).resolve().parents[1]
        / "src/flag_gems/runtime/backend/_arm/tle_raw/lib"
        / f"libflag_gems_arm_elementwise.{suffix}"
    )
    if not Path(
        os.environ.get("FLAGGEMS_ARM_ELEMENTWISE_LIBRARY", str(default))
    ).is_file():
        pytest.skip("build FLAGGEMS_BUILD_ARM_ELEMENTWISE=ON")
    from flag_gems.runtime.backend._arm.fused.prepared_elementwise import (
        PreparedAddLayerNormRaw,
        PreparedGeluErfRaw,
    )

    return PreparedGeluErfRaw, PreparedAddLayerNormRaw


def test_arm_bf16_gelu_complete_domain_and_tails(arm_bf16_elementwise):
    PreparedGeluErfRaw, _ = arm_bf16_elementwise
    import torch.nn.functional as F

    previous = torch.get_num_threads()
    generator = torch.Generator().manual_seed(1029)
    domain = (
        torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    )
    try:
        with torch.inference_mode():
            op = PreparedGeluErfRaw(threads=4)
            for threads in [1, 4, 18]:
                torch._C.set_num_threads(threads)
                for x in [
                    domain,
                    domain[torch.randperm(65536, generator=generator)].repeat(3),
                    torch.randn(17, 67, generator=generator).bfloat16(),
                    torch.empty(0, 4096, dtype=torch.bfloat16),
                ]:
                    expected = F.gelu(x, approximate="none")
                    actual = op(x)
                    torch.testing.assert_close(
                        actual, expected, atol=0, rtol=0, equal_nan=True
                    )
    finally:
        torch._C.set_num_threads(previous)


def test_arm_bf16_residual_norm_rounding_and_tails(arm_bf16_elementwise):
    _, PreparedAddLayerNormRaw = arm_bf16_elementwise
    import torch.nn.functional as F

    generator = torch.Generator().manual_seed(1030)
    with torch.inference_mode():
        for m, n in [(0, 1024), (1, 1), (17, 67), (32, 1024), (128, 1024)]:
            w = torch.randn(n, generator=generator).bfloat16()
            b = torch.randn(n, generator=generator).bfloat16()
            op = PreparedAddLayerNormRaw(w, b, 1e-5, threads=4)
            for scale in [0.0, 1e-4, 1.0, 1000.0]:
                x = (torch.randn(m, n, generator=generator) * scale).bfloat16()
                residual = torch.randn(m, n, generator=generator).bfloat16()
                expected = F.layer_norm(x + residual, (n,), w, b, 1e-5)
                actual = op(x, residual)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_arm_bf16_elementwise_invalid_inputs(arm_bf16_elementwise):
    _, PreparedAddLayerNormRaw = arm_bf16_elementwise
    w = torch.ones(1024, dtype=torch.bfloat16)
    op = PreparedAddLayerNormRaw(w, w)
    x = torch.ones(2, 1024, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        op(x.float(), x.float())
    with pytest.raises(ValueError):
        op(x[:, ::2], x[:, ::2])
    with pytest.raises(RuntimeError), torch.enable_grad():
        op(x.requires_grad_(), x)


@pytest.mark.parametrize("m,length", [(1, 599), (64, 512)])
def test_arm_ordered_attention_values(m, length):
    from flag_gems.runtime.backend._arm.ops.ordered_attention import value_product

    rng = torch.Generator().manual_seed(54)
    probs = torch.randn((16, m, length), generator=rng).softmax(-1).bfloat16()
    # KV page layout interleaves keys and values.
    values = torch.randn((length, 2, 2, 256), generator=rng).bfloat16()[:, :, 1]
    expected = torch.bmm(probs, values.transpose(0, 1).repeat_interleave(8, 0))
    assert torch.equal(value_product(probs, values), expected)


@pytest.mark.parametrize("rows,k", [(1, 2048), (8, 256)])
def test_arm_smooth_g32_expert_input(rows, k):
    from flag_gems.runtime.backend._arm.ops.smooth_a8 import smooth_rows
    from flag_gems.runtime.backend._arm.tle_raw.routed_smooth_g32 import (
        selected_gemv,
        weighted_experts,
    )

    rng = torch.Generator().manual_seed(493)
    x = torch.randn((rows, k), generator=rng).bfloat16()
    x[-1, :16] = 0
    scale = torch.rand(k, generator=rng) + 0.5
    smooth = (x.float() / scale).bfloat16().float()
    steps = smooth.abs().amax(-1, keepdim=True) / 127
    q = (smooth / torch.where(steps > 0, steps, 1)).round().clamp(-127, 127)
    padded = torch.nn.functional.pad(q, (0, 32))
    padded[:, -2:] = torch.tensor([-128, 127])
    dense, s = smooth_rows(x, scale)
    lhs, packed_s = smooth_rows(x, scale, True)
    assert torch.equal(s, steps) and torch.equal(s, packed_s)
    assert torch.equal(dense, padded)
    assert torch.equal(lhs[:, : k + 32], padded.to(torch.int8))
    assert torch.equal(
        lhs[:, -8:].contiguous().view(torch.int32),
        torch.tensor([[0, 1065353216]], dtype=torch.int32).expand(rows, 2),
    )
    zero, zero_step = smooth_rows(torch.zeros_like(x), scale)
    assert not torch.count_nonzero(zero[:, :k]) and not torch.count_nonzero(zero_step)
    path = os.getenv("FLAGGEMS_ARM_NATIVE_LIBRARY")
    if not path:
        pytest.skip("requires the packaged Arm G32 dot kernel")
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(lib._name)
    g32 = torch.ops.flag_gems_arm_g32
    n = 256
    weights = []
    for _ in range(9):
        w = torch.randint(-8, 8, (n, k), generator=rng, dtype=torch.int8)
        weights.append(
            g32.pack(
                torch.nn.functional.pad(w, (0, 32)),
                torch.rand((n, k // 32 + 1), generator=rng).bfloat16(),
                0,
            )
        )
    ids = torch.tensor([8, 4, 1, 3, 7, 2, 5, 0])
    table = torch.tensor([w.data_ptr() for w in weights])
    expected = []
    for i, e in enumerate(ids.tolist()):
        r = 0 if rows == 1 else i
        y = g32.linear(dense[r : r + 1], weights[e], n, 0, 1, 0)
        expected.append((y * steps[r]).bfloat16())
    result = selected_gemv(lhs, table, ids, s, n)
    assert torch.equal(result, torch.cat(expected))
    gates = torch.rand(8, generator=rng).bfloat16()
    acc = torch.zeros_like(result[:1])
    for i in range(8):
        acc.add_(result[i] * gates[i])
    assert torch.equal(weighted_experts(result, gates), acc)


def test_arm_grouped_smooth_experts_partial_panels():
    import ctypes
    import os

    from flag_gems.runtime.backend._arm.ops.smooth_a8 import smooth_rows
    from flag_gems.runtime.backend._arm.tle_raw.routed_smooth_g32 import (
        expert_panels,
        grouped_gemm,
        reduce_grouped,
    )

    path = os.getenv("FLAGGEMS_ARM_NATIVE_LIBRARY")
    if not path:
        pytest.skip("Test requires the packaged Arm G32 I8MM kernel")
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(lib._name)
    g32 = torch.ops.flag_gems_arm_g32
    rng = torch.Generator().manual_seed(82)
    k, n = 256, 512
    ids = torch.tensor([[2, 0], [3, 2], [0, 2], [3, 2], [2, 0]])
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=4).tolist()
    inp = torch.randn((len(ids), k), generator=rng).bfloat16()
    packed, scales = smooth_rows(inp, torch.ones(k), unit=True)
    rows = order // ids.shape[1]
    rhs = [
        g32.pack(
            torch.nn.functional.pad(
                torch.randint(-8, 8, (n, k), generator=rng, dtype=torch.int8), (0, 32)
            ),
            torch.rand((n, k // 32 + 1), generator=rng).bfloat16(),
            0,
        )
        for _ in counts
    ]
    expr = grouped_gemm(
        packed[rows],
        scales[rows],
        torch.tensor([w.data_ptr() for w in rhs]),
        expert_panels(counts),
        n,
    )
    expected = []
    start = 0
    for w, count in zip(rhs, counts):
        if count:
            idx = rows[start : start + count]
            expected.append(
                (g32.linear(packed[idx], w, n, 0, 1, 0) * scales[idx]).bfloat16()
            )
            start += count
    assert torch.equal(torch.cat(expected), expr)
    gates = torch.rand(ids.shape, generator=rng).bfloat16()
    slots = ids.argsort(1)
    positions = order.argsort().reshape_as(ids).gather(1, slots)
    actual = reduce_grouped(expr, gates.gather(1, slots), positions)
    ordered = torch.zeros_like(actual)
    for j in range(ids.shape[1]):
        ordered.add_(expr[positions[:, j]] * gates.gather(1, slots)[:, j, None])
    assert torch.equal(actual, ordered)


def test_arm_single_token_moe_finish():
    from flag_gems.runtime.backend._arm.ops.residual_mix import finish_experts

    rng = torch.Generator().manual_seed(123)

    def values(*shape):
        return torch.randn(shape, generator=rng).bfloat16()

    residual = values(1, 8192)
    experts = values(8, 2048)
    gates = values(8)
    shared = values(1, 2048)
    shared_gate = values(1, 1)
    inject = values(1, 4)
    acc = torch.zeros_like(shared)
    for i in range(8):
        acc.add_(experts[i] * gates[i])
    acc = acc + shared * shared_gate
    expected = residual + (acc[:, None, :] * inject[:, :, None]).flatten(1)
    torch.testing.assert_close(
        finish_experts(residual, experts, gates, shared, shared_gate, inject),
        expected,
        rtol=0,
        atol=0,
    )


def test_arm_shared_and_routed_expert_smooth_scales():
    from flag_gems.runtime.backend._arm.ops.smooth_a8 import smooth_rows
    from flag_gems.runtime.backend._arm.tle_raw.routed_smooth_g32 import expert_pair

    path = os.environ.get("FLAGGEMS_ARM_NATIVE_LIBRARY")
    if not path:
        pytest.skip("Test requires the packaged Arm G32 dot kernel")
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    torch.ops.load_library(lib._name)
    g32 = torch.ops.flag_gems_arm_g32
    rng = torch.Generator().manual_seed(120)
    h, mid = 256, 128

    def pack(n, k):
        q = torch.nn.functional.pad(
            torch.randint(-8, 8, (n, k), generator=rng, dtype=torch.int8), (0, 32)
        )
        return g32.pack(q, torch.rand(n, k // 32 + 1, generator=rng).bfloat16(), 0)

    up = [pack(2 * mid, h) for _ in range(9)]
    down = [pack(h, mid) for _ in range(9)]
    tables = [torch.tensor([t.data_ptr() for t in w[:8]]) for w in (up, down)]
    x = torch.randn(1, h, generator=rng).bfloat16()
    s0 = torch.ones(h)
    s1 = torch.rand(h, generator=rng) + 0.1
    s2 = torch.ones(mid)
    s3 = torch.rand(mid, generator=rng) + 0.2
    l0, a0 = smooth_rows(x, s0, True, unit=True)
    l1, a1 = smooth_rows(x, s1, True)
    idx = torch.arange(8)
    out = expert_pair(
        l0, a0, tables, idx, s2, h, mid, True, (l1, a1, up[-1], down[-1], s3, False)
    )
    ref = []
    for e in range(9):
        q, a = smooth_rows(x, s0 if e < 8 else s1)
        gate, value = (
            (g32.linear(q, up[e], 2 * mid, 0, 1, 0) * a).bfloat16().chunk(2, -1)
        )
        q, a = smooth_rows(torch.nn.functional.silu(gate) * value, s2 if e < 8 else s3)
        ref.append((g32.linear(q, down[e], h, 0, 1, 0) * a).bfloat16())
    assert torch.equal(torch.cat(ref),out)


@pytest.mark.parametrize("n,k", [(260, 8192), (8192, 256)])
def test_arm_ordered_bf16_prefill_projection(n, k):
    from flag_gems.runtime.backend._arm.fused.ordered_bf16 import (
        _library,
        ordered_bf16_linear,
    )

    if _library() is None:
        pytest.skip("Requires the M5 SME kernel")
    rng = torch.Generator().manual_seed(834)
    x = torch.randn(512, k, generator=rng).bfloat16()
    w = torch.randn(n, k, generator=rng).bfloat16()
    with torch.inference_mode():
        assert torch.equal(ordered_bf16_linear(x, w), torch.nn.functional.linear(x, w))


def test_arm_prefill_mix_preserves_bf16_rounding():
    from flag_gems.runtime.backend._arm.ops.residual_mix import low_gain, table_mix

    rng = torch.Generator().manual_seed(932)
    proj = torch.randn(512, 260, generator=rng).bfloat16()
    logits = torch.randn(512, 8192, generator=rng).bfloat16()
    x = torch.randn(512, 8192, generator=rng).bfloat16()
    low, gain = low_gain(proj)
    assert torch.equal(low, torch.nn.functional.silu(proj[:, :256] / 4))
    assert torch.equal(gain, 2 * (proj[:, 256:] / 4).sigmoid())
    expected = (logits.sigmoid() * x).view(512, 4, 2048).mean(1)
    assert torch.equal(table_mix(logits, x), expected)
