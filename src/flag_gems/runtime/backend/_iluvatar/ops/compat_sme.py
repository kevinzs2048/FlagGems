import triton
import triton.language as tl
from triton.language import core

@core.extern
def _issue(s,d,p,_semantic=None):
    return core.extern_elementwise('mr_sme','',[s,d,p],{(tl.uint64,tl.uint32,tl.int32):('copy_sme',tl.int32)},is_pure=False,_semantic=_semantic)

@core.extern
def _drain(tag,_semantic=None):
    return core.extern_elementwise('mr_sme','',[tag],{(tl.int32,):('drain_sme',tl.int32)},is_pure=False,_semantic=_semantic)

@triton.jit
def copy(src,dst,active):
    _issue(src.to(tl.uint64),dst.to(tl.uint64).to(tl.uint32),active.to(tl.int32))

@triton.jit
def wait(count:tl.constexpr,drain_reads:tl.constexpr=False):
    _drain(tl.full((),0,tl.int32))
    tl.debug_barrier()
