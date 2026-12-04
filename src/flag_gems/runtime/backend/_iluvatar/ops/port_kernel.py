import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from . import compat_sme as sme

@triton.jit
def flat(X,W,Y,N:tl.constexpr,K:tl.constexpr):
    X+=tl.program_id(1)*K
    Y+=tl.program_id(1)*N
    ce: tl.constexpr = tle.gpu.BlockEncoding([1,1],[1,64],[16,1],[1,0])
    ae: tl.constexpr = tle.gpu.BlockEncoding([1,8],[32,2],[8,2],[1,0])
    cp = tle.gpu.set_layout(tl.arange(0,16)[:,None],ce)
    group = cp%2
    tile = cp//2
    arena = tle.gpu.alloc([32768],dtype=tl.bfloat16,
        layout=tle.gpu.swizzled_shared_layout(1,1,1,[0],1,[1],[1],[0]),nv_mma_shared_layout=False)
    base = tle.gpu.local_ptr(arena,(0,))
    n = tl.arange(0,256)[:,None]
    k = tl.arange(0,64)[None,:]
    indices = tle.gpu.set_layout(tl.broadcast_to((k//16)*4096+n*16+k%16,[256,64]),ae)
    # Four K16 payloads occupy each K64 generation; keep two generations live.
    ns=tl.program_id(0)*256
    active_rows = tl.minimum(N-ns,256)
    weight = W + ns*16
    acc = tle.gpu.set_layout(tl.zeros([256,64],tl.float32),ae)
    for initial in tl.static_range(2):
        off = (initial*4+group)*(N*16)+tile*512
        for kpart in tl.static_range(2):
            sme.copy(weight+off+kpart*2*(N*16),base+initial*16384+(group+kpart*2)*4096+tile*512,active=tile*32+32<=active_rows)
    for step in range((K//64)):
        slot=(step%2)*16384
        if step<(K//64-2):
            sme.wait(2)
        else:
            sme.wait(0)
        matrix=tl.load(tle.gpu.set_layout(base+slot+indices,ae),mask=n//32*32+32<=active_rows,other=0).to(tl.float32)
        # Tail rows which lack a complete N32 transfer use their actual packed loads.
        direct=tl.load(tle.gpu.set_layout(weight+(step*4+k//16)*(N*16)+n*16+k%16,ae),mask=(n<active_rows)&(n//32*32+32>active_rows),other=0).to(tl.float32)
        matrix=tl.where(n//32*32+32<=active_rows,matrix,direct)
        source=tl.load(tle.gpu.set_layout(X+step*64+tl.arange(0,64),tle.gpu.SlicedEncoding(0,ae))).to(tl.float32)
        acc=tle.gpu.set_layout(acc+matrix*source[None,:],ae)
        sme.wait(2,drain_reads=True)
        if step<(K//64-2):
            off=((step+2)*4+group)*(N*16)+tile*512
            for kpart in tl.static_range(2):
                sme.copy(weight+off+kpart*2*(N*16),base+slot+(group+kpart*2)*4096+tile*512,active=tile*32+32<=active_rows)
    sme.wait(0,drain_reads=True)

    # Keep the original sequential four-register fold and XOR 8/4/2/1
    # while the consuming warps retain their accumulator ownership.
    partials=tl.sum(acc.reshape(256,16,4),2)

    partials=tl.sum(partials.reshape(256,2,8),1)
    partials=tl.sum(partials.reshape(256,2,4),1)
    partials=tl.sum(partials.reshape(256,2,2),1)
    partials=tl.sum(partials.reshape(256,2,1),1)
    dense_result=partials.reshape(256)
    tl.store(tle.gpu.set_layout(Y+ns+tl.arange(0,256),tle.gpu.SlicedEncoding(1,ae)),dense_result.to(tl.bfloat16),mask=tl.arange(0,256)<active_rows)

@triton.jit
def wide(X,W,Y,N:tl.constexpr,K:tl.constexpr):
    X+=tl.program_id(1)*K
    Y+=tl.program_id(1)*N
    ce: tl.constexpr=tle.gpu.BlockEncoding([1,1],[1,64],[16,1],[1,0])
    ae: tl.constexpr=tle.gpu.BlockEncoding([1,8],[32,2],[16,1],[1,0])
    cp=tle.gpu.set_layout(tl.arange(0,16)[:,None],ce)
    arena=tle.gpu.alloc([32768],dtype=tl.bfloat16,
        layout=tle.gpu.swizzled_shared_layout(1,1,1,[0],1,[1],[1],[0]),nv_mma_shared_layout=False)
    base=tle.gpu.local_ptr(arena,(0,))
    n=tl.arange(0,512)[:,None]
    k=tl.arange(0,32)[None,:]
    indices=tle.gpu.set_layout(tl.broadcast_to((k//16)*8192+n*16+k%16,[512,32]),ae)
    ns=tl.program_id(0)*512
    active_rows=tl.minimum(N-ns,512)
    weight=W+ns*16
    source=X
    acc0=tle.gpu.set_layout(tl.zeros([512,32],tl.float32),ae)
    acc1=tle.gpu.set_layout(tl.zeros([512,32],tl.float32),ae)
    for initial in tl.static_range(2):
        for kp in tl.static_range(2):
            sme.copy(weight+(initial*2+kp)*(N*16)+cp*512,
                base+initial*16384+kp*8192+cp*512,active=cp*32+32<=active_rows)
    for step in range((K//64)):
        for half in tl.static_range(2):
            generation=step*2+half
            slot=half*16384
            if generation<(K//32-2):
                sme.wait(2)
            else:
                sme.wait(0)
            matrix=tl.load(tle.gpu.set_layout(base+slot+indices,ae),mask=n//32*32+32<=active_rows,other=0).to(tl.float32)
            direct=tl.load(tle.gpu.set_layout(weight+(step*4+half*2+k//16)*(N*16)+n*16+k%16,ae),mask=(n<active_rows)&(n//32*32+32>active_rows),other=0).to(tl.float32)
            matrix=tl.where(n//32*32+32<=active_rows,matrix,direct)
            value=tl.load(tle.gpu.set_layout(source+step*64+half*32+tl.arange(0,32),tle.gpu.SlicedEncoding(0,ae))).to(tl.float32)
            if half==0:
                acc0=tle.gpu.set_layout(acc0+matrix*value[None,:],ae)
            else:
                acc1=tle.gpu.set_layout(acc1+matrix*value[None,:],ae)
            sme.wait(2,drain_reads=True)
            if generation<(K//32-2):
                for kp in tl.static_range(2):
                    sme.copy(weight+((generation+2)*2+kp)*(N*16)+cp*512,
                        base+slot+kp*8192+cp*512,active=cp*32+32<=active_rows)
    sme.wait(0,drain_reads=True)

    # Preserve each K64 stream; merge distant halves before reducing within them.
    p0=tl.sum(acc0.reshape(512,8,4),2)
    p1=tl.sum(acc1.reshape(512,8,4),2)
    partials=p0+p1

    partials=tl.sum(partials.reshape(512,2,4),1)
    partials=tl.sum(partials.reshape(512,2,2),1)
    partials=tl.sum(partials.reshape(512,2,1),1)
    dense_result=partials.reshape(512)
    tl.store(tle.gpu.set_layout(Y+ns+tl.arange(0,512),tle.gpu.SlicedEncoding(1,ae)),dense_result.to(tl.bfloat16),mask=tl.arange(0,512)<active_rows)
