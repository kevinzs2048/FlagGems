import pytest
import torch

import flag_gems
from flag_gems.fused.moe_w4a16_gemv import invoke_fused_moe_wna16_gemv

device = flag_gems.device


def _dequant(B, S, group):
    # B: [E, N, K//2] uint8, low nibble first; uint4b8
    lo = (B & 0xF).to(torch.int32)
    hi = (B >> 4).to(torch.int32)
    q = torch.stack([lo, hi], -1).reshape(B.shape[0], B.shape[1], -1).float() - 8.0
    return q * S.float().repeat_interleave(group, dim=2)


def _align(ids, E, bm, num_valid):
    """Per-expert blocks of bm rows, padded with num_valid (vLLM layout)."""
    sorted_ids, expert_ids = [], []
    flat = ids.flatten().tolist()
    for e in range(E):
        rows = [i for i, x in enumerate(flat) if x == e]
        while rows:
            blk, rows = rows[:bm], rows[bm:]
            sorted_ids += blk + [num_valid] * (bm - len(blk))
            expert_ids.append(e)
    st = torch.tensor(sorted_ids, dtype=torch.int32, device=device)
    ex = torch.tensor(expert_ids, dtype=torch.int32, device=device)
    return st, ex, torch.tensor([st.numel()], dtype=torch.int32, device=device)


@pytest.mark.moe_w4a16_gemv
@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("stage", ["w13", "w2"])
@pytest.mark.parametrize("M", [1, 4])
@pytest.mark.parametrize("legacy", ["0", "1"])
def test_moe_w4a16_gemv_accuracy(group, stage, M, legacy, monkeypatch):
    monkeypatch.setenv("FLAGGEMS_MOE_W4_GEMV_LEGACY", legacy)
    torch.manual_seed(0)
    E, top_k, bm = 16, 4, 16
    N, K = (256, 512) if stage == "w13" else (512, 128)
    tk = top_k if stage == "w13" else 1
    rows_a = M if stage == "w13" else M * top_k
    A = (torch.randn(rows_a, K, device=device) * 0.1).to(torch.bfloat16)
    B = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=device)
    S = (torch.rand(E, N, K // group, device=device) * 1e-2).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=device)[:top_k] for _ in range(M)]).to(torch.int32)
    tw = torch.rand(M, top_k, device=device)
    st, ex, ntpp = _align(ids, E, bm, M * top_k)
    C = torch.zeros(M, top_k, N, device=device, dtype=torch.bfloat16)
    mul = stage == "w2"
    invoke_fused_moe_wna16_gemv(A, B, C, S, tw, st, ex, ntpp, mul, tk, bm, group)
    W = _dequant(B, S, group)
    ref = torch.empty(M, top_k, N, device=device)
    for m in range(M):
        for j in range(top_k):
            a = A[m] if stage == "w13" else A[m * top_k + j]
            r = W[ids[m, j]] @ a.float()
            ref[m, j] = r * tw[m, j] if mul else r
    err = (C.float() - ref).abs().max().item()
    assert err <= 1e-2 * ref.abs().max().item() + 1e-3, err
