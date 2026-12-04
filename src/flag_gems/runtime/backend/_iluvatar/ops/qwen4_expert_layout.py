"""Lossless in-place byte permutation between Qwen4 expert layouts on MR-V100."""
import triton
import triton.language as tl

@triton.jit
def _expert_layout(W, GROUPS: tl.constexpr, PACK: tl.constexpr):
    # Each CTA exclusively owns the complete [16 rows, GROUPS, 4 words, 4 bytes] tile.
    tile_bytes: tl.constexpr = 256 * GROUPS
    i = tl.arange(0,tile_bytes)
    if PACK:
        # Packed memory is [group,byte,row,word].
        word = i % 4
        row = i // 4 % 16
        byte = i // 64 % 4
        group = i // 256
        src = ((row * GROUPS + group) * 4 + word) * 4 + byte
    else:
        byte = i % 4
        word = i // 4 % 4
        group = i // 16 % GROUPS
        row = i // (16 * GROUPS)
        src = ((group * 4 + byte) * 16 + row) * 4 + word
    tile = W + tl.program_id(0).to(tl.int64) * tile_bytes
    values = tl.load(tile + src)
    # All waves must finish reading the old tile before any wave writes the new one.
    tl.debug_barrier()
    tl.store(tile+i,values)

def permute_(w, pack, warps=8):
    if not (w.is_cuda and w.is_contiguous() and w.element_size()==1 and w.ndim==3
            and w.shape[1]%16==0 and w.shape[2] in (256,1024)):
        raise ValueError('expected contiguous Qwen4 packed W4 expert bytes')
    groups=w.shape[2]//16
    _expert_layout[(w.shape[0]*(w.shape[1]//16),)](w,groups,pack,num_warps=warps,num_stages=1)
