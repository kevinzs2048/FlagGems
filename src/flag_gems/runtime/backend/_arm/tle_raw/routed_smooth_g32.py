"""Dispatch selected G32 expert weight tiles using the packaged KleidiAI dot kernel."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cpu import libdevice
from triton.language.extra.cpu.tle_ops import raw_call

from ..ops.residual_mix import silu_bf16_table


@triton.jit(
    do_not_specialize_on_alignment=["LHS", "TABLE", "IDS", "OUTPUT", "SCALE", "FINAL"]
)
def _selected_gemv(
    LHS,
    TABLE,
    IDS,
    OUTPUT,
    SCALE,
    FINAL,
    K: tl.constexpr,
    N: tl.constexpr,
    BROADCAST: tl.constexpr,
    TILE: tl.constexpr,
    CONTIGUOUS: tl.constexpr = False,
):
    expert_row = tl.program_id(1) if CONTIGUOUS else tl.program_id(0)
    stripe = (tl.program_id(0) if CONTIGUOUS else tl.program_id(1)) * TILE
    expert = tl.load(IDS + expert_row)
    rhs = tl.load(TABLE + expert).to(tl.uint64)
    # The existing 8-output NEON weight pack stores 18 bytes per G32 group
    # and two FP32 metadata fields per output channel.
    rhs += stripe * (K // 32 * 18 + 8)
    lhs = LHS if BROADCAST else LHS + expert_row * (K + 8)
    dst = OUTPUT + expert_row * N + stripe
    one = tl.full((), 1, tl.uint64)
    n = tl.full((), TILE, tl.uint64)
    k = tl.full((), K, tl.uint64)
    group = tl.full((), 32, tl.uint64)
    rstride = tl.full((), N * 4, tl.uint64)
    cstride = tl.full((), 4, tl.uint64)
    raw_call(
        "kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod",
        one,
        n,
        k,
        group,
        lhs.to(tl.uint64),
        rhs,
        dst.to(tl.uint64),
        rstride,
        cstride,
        -float("inf"),
        float("inf"),
        result_dtype=None,
    )
    cols = stripe + tl.arange(0, TILE)
    value = tl.load(OUTPUT + expert_row * N + cols)
    step = tl.load(SCALE if BROADCAST else SCALE + expert_row)
    tl.store(FINAL + expert_row * N + cols, value * step)


_launchers = {}


def selected_gemv(lhs, table, ids, step, n, tile=64, contiguous=True):
    assert (
        lhs.device.type
        == table.device.type
        == ids.device.type
        == step.device.type
        == "cpu"
    )
    assert (
        lhs.dtype == torch.int8
        and ids.dtype == table.dtype == torch.int64
        and step.dtype == torch.float32
    )
    experts = ids.numel()
    assert lhs.shape[0] in (1, experts) and step.shape == (lhs.shape[0], 1)
    k = lhs.shape[1] - 8
    assert k % 32 == 0 and n % 64 == 0 and lhs.is_contiguous() and ids.is_contiguous()
    out = torch.empty((experts, n), dtype=torch.float32, device=lhs.device)
    final = torch.empty((experts, n), dtype=torch.bfloat16, device=lhs.device)
    assert n % tile == 0
    grid = (n // tile, experts, 1) if contiguous else (experts, n // tile, 1)
    broadcast = lhs.shape[0] == 1
    key = (experts, k, n, broadcast, tile, contiguous)
    args = (lhs, table, ids, out, step, final, k, n, broadcast, tile, contiguous)
    launch = _launchers.get(key)
    if launch is None:
        kernel = _selected_gemv[grid](*args)
        _launchers[key] = kernel[grid]
    else:
        launch(*args)
    return final


@triton.jit
def _reduce_experts(X, G, Y, N: tl.constexpr, TOP: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for i in tl.static_range(TOP):
        x = tl.load(X + i * N + cols).to(tl.float32)
        g = tl.load(G + i).to(tl.float32)
        term = (x * g).to(tl.bfloat16).to(tl.float32)
        acc = (acc + term).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + cols, acc)


def weighted_experts(x, g):
    assert (
        x.device.type == g.device.type == "cpu" and x.dtype == g.dtype == torch.bfloat16
    )
    top, n = x.shape
    assert g.shape == (top,)
    assert n % 256 == 0 and x.is_contiguous() and g.is_contiguous()
    out = torch.empty((1, n), dtype=x.dtype, device=x.device)
    _reduce_experts[(n // 256,)](
        x, g, out, n, top, 256, num_cpu_threads=1, enable_fp_fusion=False
    )
    return out


@triton.jit(do_not_specialize_on_alignment=["X", "JOBS", "PACK"])
def _pack_panels(X, JOBS, PACK, K: tl.constexpr):
    panel = tl.program_id(0)
    start = tl.load(JOBS + 3 * panel)
    rows = tl.load(JOBS + 3 * panel + 1)
    raw_call(
        "kai_run_lhs_quant_pack_qai8dxp_f32",
        rows.to(tl.uint64),
        tl.full((), K, tl.uint64),
        tl.full((), 4, tl.uint64),
        tl.full((), 16, tl.uint64),
        tl.full((), 2, tl.uint64),
        tl.full((), 0, tl.uint64),
        (X + start * K).to(tl.uint64),
        tl.full((), K * 4, tl.uint64),
        (PACK + panel * 4 * (K + 8)).to(tl.uint64),
        result_dtype=None,
    )


@triton.jit(do_not_specialize_on_alignment=["PACK", "TABLE", "JOBS", "TEMP", "S", "Y"])
def _panel_matmul(
    PACK, TABLE, JOBS, TEMP, S, Y, K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr
):
    panel = tl.program_id(0)
    stripe = tl.program_id(1) * TILE
    start = tl.load(JOBS + 3 * panel)
    rows = tl.load(JOBS + 3 * panel + 1)
    expert = tl.load(JOBS + 3 * panel + 2)
    rhs = tl.load(TABLE + expert).to(tl.uint64) + stripe * (K // 32 * 18 + 8)
    raw_call(
        "kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm",
        rows.to(tl.uint64),
        tl.full((), TILE, tl.uint64),
        tl.full((), K, tl.uint64),
        tl.full((), 32, tl.uint64),
        (PACK + panel * 4 * (K + 8)).to(tl.uint64),
        rhs,
        (TEMP + start * N + stripe).to(tl.uint64),
        tl.full((), N * 4, tl.uint64),
        tl.full((), 4, tl.uint64),
        -float("inf"),
        float("inf"),
        result_dtype=None,
    )
    r = tl.arange(0, 4)
    c = stripe + tl.arange(0, TILE)
    pos = (start + r[:, None]) * N + c[None, :]
    values = tl.load(TEMP + pos, r[:, None] < rows, 0)
    scale = tl.load(S + start + r, r < rows, 0)
    tl.store(Y + pos, values * scale[:, None], r[:, None] < rows)


def expert_panels(counts):
    jobs = []
    start = 0
    for expert, count in enumerate(counts):
        jobs.extend((start + i, min(4, count - i), expert) for i in range(0, count, 4))
        start += count
    return torch.tensor(jobs, dtype=torch.int32)


def grouped_gemm(x, step, table, jobs, n):
    m, k = x.shape
    tile = min(256, n)
    assert n % tile == 0 and k % 32 == 0 and x.is_contiguous()
    panels = jobs.shape[0]
    lhs = torch.empty((panels, 4 * (k + 8)), dtype=torch.uint8)
    scratch = torch.empty((m, n), dtype=torch.float32)
    y = torch.empty((m, n), dtype=torch.bfloat16)
    _pack_panels[(panels,)](x, jobs, lhs, k)
    _panel_matmul[(panels, n // tile)](lhs, table, jobs, scratch, step, y, k, n, tile)
    return y


@triton.jit
def _scatter_reduce(
    X, G, POS, Y, N: tl.constexpr, TOP: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    acc = tl.full((TILE,), 0, tl.float32)
    for i in tl.static_range(TOP):
        pos = tl.load(POS + row * TOP + i)
        x = tl.load(X + pos * N + cols).to(tl.float32)
        g = tl.load(G + row * TOP + i).to(tl.float32)
        acc = (
            (acc + (x * g).to(tl.bfloat16).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    tl.store(Y + row * N + cols, acc)


def reduce_grouped(x, gates, positions):
    m, top = gates.shape
    n = x.shape[1]
    out = torch.empty((m, n), dtype=x.dtype)
    assert n % 256 == 0 and gates.is_contiguous() and positions.is_contiguous()
    _scatter_reduce[(m, n // 256)](
        x, gates, positions, out, n, top, 256, enable_fp_fusion=False
    )
    return out


@triton.jit
def _dot_row(lhs, rhs, dst, N: tl.constexpr, K: tl.constexpr):
    raw_call(
        "kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod",
        tl.full((), 1, tl.uint64),
        tl.full((), N, tl.uint64),
        tl.full((), K, tl.uint64),
        tl.full((), 32, tl.uint64),
        lhs.to(tl.uint64),
        rhs,
        dst.to(tl.uint64),
        tl.full((), N * 4, tl.uint64),
        tl.full((), 4, tl.uint64),
        -float("inf"),
        float("inf"),
        result_dtype=None,
    )


@triton.jit(
    do_not_specialize_on_alignment=[
        "LHS",
        "STEP",
        "UP",
        "DOWN",
        "IDS",
        "S",
        "GU",
        "Q",
        "TMP",
        "Y",
    ]
)
def _expert_pair(
    LHS,
    STEP,
    UP,
    DOWN,
    IDS,
    S,
    GU,
    Q,
    TMP,
    Y,
    SH_LHS,
    SH_STEP,
    SH_UP,
    SH_DOWN,
    SH_S,
    SILU,
    H: tl.constexpr,
    MID: tl.constexpr,
    UNIT: tl.constexpr,
    TOP: tl.constexpr,
    SHARED: tl.constexpr,
    SH_UNIT: tl.constexpr,
):
    e = tl.program_id(0)
    # The shared row uses its own weights. Keep the speculative table read in bounds.
    idx = tl.load(IDS + tl.minimum(e, TOP - 1))
    up_rhs = tl.load(UP + idx).to(tl.uint64)
    down_rhs = tl.load(DOWN + idx).to(tl.uint64)
    lhs = LHS
    scale = tl.load(STEP)
    if SHARED:
        if e == TOP:
            up_rhs = SH_UP.to(tl.uint64)
            down_rhs = SH_DOWN.to(tl.uint64)
            lhs = SH_LHS
            scale = tl.load(SH_STEP)
    _dot_row(lhs, up_rhs, GU + e * 2 * MID, 2 * MID, H + 32)
    c = tl.arange(0, MID)
    a = (tl.load(GU + e * 2 * MID + c) * scale).to(tl.bfloat16).to(tl.float32)
    u = (tl.load(GU + e * 2 * MID + MID + c) * scale).to(tl.bfloat16).to(tl.float32)
    bits = a.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    silu = tl.load(SILU + bits).to(tl.float32)
    act = (silu * u).to(tl.bfloat16).to(tl.float32)
    if SHARED:
        if e == TOP:
            if not SH_UNIT:
                act = tl.div_rn(act, tl.load(SH_S + c)).to(tl.bfloat16).to(tl.float32)
        elif not UNIT:
            act = tl.div_rn(act, tl.load(S + c)).to(tl.bfloat16).to(tl.float32)
    elif not UNIT:
        act = tl.div_rn(act, tl.load(S + c)).to(tl.bfloat16).to(tl.float32)
    step = tl.div_rn(tl.max(tl.abs(act), 0), 127.0)
    row = Q + e * (MID + 40)
    q = libdevice.rint(tl.div_rn(act, tl.where(step > 0, step, 1.0)))
    tl.store(row + c, tl.minimum(127.0, tl.maximum(-127.0, q)))
    pad = tl.arange(0, 32)
    tl.store(row + MID + pad, tl.where(pad == 30, -128, tl.where(pad == 31, 127, 0)))
    meta = (row + MID + 32).to(tl.pointer_type(tl.uint32))
    tl.store(meta, 0)
    tl.store(meta + 1, 0x3F800000)
    _dot_row(row, down_rhs, TMP + e * H, H, MID + 32)
    for off in range(0, H, 128):
        out = e * H + off + tl.arange(0, 128)
        tl.store(Y + out, tl.load(TMP + out) * step)


def expert_pair(lhs, step, tables, idx, smooth, h, mid, unit, shared=None):
    top = idx.numel()
    count = top + (shared is not None)
    sh_lhs, sh_step, sh_up, sh_down, sh_s, sh_unit = (
        shared if shared is not None else (lhs, step, lhs, lhs, smooth, True)
    )
    gu = torch.empty((count, 2 * mid), dtype=torch.float32)
    q = torch.empty((count, mid + 40), dtype=torch.int8)
    tmp = torch.empty((count, h), dtype=torch.float32)
    out = torch.empty((count, h), dtype=torch.bfloat16)
    args = (
        lhs,
        step,
        tables[0],
        tables[1],
        idx,
        smooth,
        gu,
        q,
        tmp,
        out,
        sh_lhs,
        sh_step,
        sh_up,
        sh_down,
        sh_s,
        silu_bf16_table(),
        h,
        mid,
        unit,
        top,
        shared is not None,
        sh_unit,
    )
    key = ("pair", count, h, mid, unit, shared is not None, sh_unit)
    grid = (count, 1, 1)
    launch = _launchers.get(key)
    if launch is None:
        compiled = _expert_pair[grid](*args, enable_fp_fusion=False)
        _launchers[key] = compiled[grid]
    else:
        launch(*args)
    return out
