# Adapted from FlagTree's Iluvatar TLE GEMM test. See PERFORMANCE.md.
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
def _make_tle_gemm_kernel(tl_dtype, acc_tl_dtype, out_tl_dtype, use_ieee_flag):
    use_ieee = tl.constexpr(use_ieee_flag)

    @triton.jit
    def _kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        A_LAYOUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_tl_dtype)
        # A_LAYOUT=None keeps the row-major nv_mma_shared_layout default; a
        # col-major A needs an explicitly matching TCU buffer instead.
        a_smem = tle.gpu.alloc([BLOCK_M, BLOCK_K], dtype=tl_dtype, layout=A_LAYOUT, scope=tle.gpu.smem,
                               nv_mma_shared_layout=True)
        b_smem = tle.gpu.alloc([BLOCK_K, BLOCK_N], dtype=tl_dtype, layout=None, scope=tle.gpu.smem,
                               nv_mma_shared_layout=True)
        a_row_ids = tl.broadcast_to(tl.arange(0, BLOCK_M)[:, None], (BLOCK_M, BLOCK_K))
        a_col_ids = tl.broadcast_to(tl.arange(0, BLOCK_K)[None, :], (BLOCK_M, BLOCK_K))
        b_row_ids = tl.broadcast_to(tl.arange(0, BLOCK_K)[:, None], (BLOCK_K, BLOCK_N))
        b_col_ids = tl.broadcast_to(tl.arange(0, BLOCK_N)[None, :], (BLOCK_K, BLOCK_N))
        a_smem_ptrs = tle.gpu.local_ptr(a_smem, (a_row_ids, a_col_ids))
        b_smem_ptrs = tle.gpu.local_ptr(b_smem, (b_row_ids, b_col_ids))

        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + (offs_m % M)[:, None] * stride_am + k_offs[None, :] * stride_ak
            b_ptrs = b_ptr + k_offs[:, None] * stride_bk + offs_n[None, :] * stride_bn
            tle.gpu.copy(a_ptrs, a_smem, [BLOCK_M, BLOCK_K])
            tle.gpu.copy(b_ptrs, b_smem, [BLOCK_K, BLOCK_N])
            a_tile = tl.load(a_smem_ptrs)
            b_tile = tl.load(b_smem_ptrs)
            if use_ieee:
                accumulator = tl.dot(a_tile, b_tile, accumulator, input_precision="ieee")
            else:
                accumulator = tl.dot(a_tile, b_tile, accumulator, out_dtype=acc_tl_dtype)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, accumulator.to(out_tl_dtype), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    return _kernel


# name, torch_in, torch_out, tl_in, tl_acc, tl_out, use_ieee
_DTYPE_SPECS = [
    ("float16", torch.float16, torch.float16, tl.float16, tl.float32, tl.float16, False),
    ("float16_out32", torch.float16, torch.float32, tl.float16, tl.float32, tl.float32, False),
    ("bfloat16", torch.bfloat16, torch.bfloat16, tl.bfloat16, tl.float32, tl.bfloat16, False),
    ("float32", torch.float32, torch.float32, tl.float32, tl.float32, tl.float32, True),
    ("int8", torch.int8, torch.int8, tl.int8, tl.int32, tl.int8, False),
]

_GEMM_KERNELS = {
    name: _make_tle_gemm_kernel(tl_in, tl_acc, tl_out, use_ieee)
    for name, _, _, tl_in, tl_acc, tl_out, use_ieee in _DTYPE_SPECS
}


def _launch_gemm(a, b, c, BLOCK_M, BLOCK_N, BLOCK_K, dtype_name, a_layout=None, **kwargs):
    M, K = a.shape
    Kb, N = b.shape
    assert K == Kb and c.shape == (M, N)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    return _GEMM_KERNELS[dtype_name][grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                           c.stride(0), c.stride(1), a_layout, BLOCK_M, BLOCK_N, BLOCK_K, **kwargs)



# Inference-only experiment for immutable model weights.
_cache = {}
_seen = set()
_choices = {(1,8192,256):(64,64), (2,8192,256):(64,64),
            (1,9216,2048):(64,64), (2,256,2048):(128,128),
            (2,2048,4096):(128,128)}

def trial_linear(x, w, batch, n, k):
    key=(w.device,w.data_ptr(),n,k)
    if key not in _cache:
        if torch.cuda.is_current_stream_capturing():
            return None
        _cache[key]=(w, w.T.contiguous())
    cfg=_choices.get((batch,n,k))
    if cfg is None:
        return None
    name=batch,n,k,torch.cuda.is_current_stream_capturing()
    if name not in _seen:
        print('QWEN4_TLE_DENSE',name,flush=True)
        _seen.add(name)
    y=torch.empty((batch,n),device=x.device,dtype=x.dtype)
    _launch_gemm(x.view(batch,k),_cache[key][1],y,16,*cfg,'bfloat16',num_warps=4,num_stages=1)
    return y.view(*x.shape[:-1],n)
