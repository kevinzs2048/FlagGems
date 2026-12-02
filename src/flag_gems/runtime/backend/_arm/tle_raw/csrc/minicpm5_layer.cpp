#include "raw_dispatch.h"
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <array>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
using at::Tensor;
using BF=at::BFloat16;
using Stack=std::vector<c10::IValue>;
static Tensor callop(const c10::OperatorHandle &op,Stack stack){
    op.callBoxed(&stack);
    return std::move(stack.back()).toTensor();
}
static Tensor proj(const Tensor& x,const Tensor& w,int64_t n,int64_t threads){
    static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("flag_gems_arm_g32::linear","raw");
    return callop(op,{x,w,n,int64_t(0),threads,int64_t(-1),false});
}
#if defined(__APPLE__)
#include "runtime_kai.h"
#include <c10/util/ParallelGuard.h>
#include <ATen/core/grad_mode.h>
#include <omp.h>

// All sixteen experts consume the same row. Pack it once using the Torch
// library that built these RHS weights. Each down projection has its own row.
static Tensor routed(const Tensor& x, const Tensor& ids, const Tensor& gates,
                     const Tensor& w1, const Tensor& w2) {
    constexpr int hidden = 2048, intermediate = 512, top = 16, group = 32;
    const char* policy = std::getenv("FLAGGEMS_ARM_MOE_DECODE_THREADS");
    char* end = nullptr;
    const long requested = policy ? std::strtol(policy, &end, 10) : 0;
    if (!policy || !*policy || *end || requested < 1 || requested > 64) {
        static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("flag_gems_arm_g32::moe_decode", "raw");
        return callop(op, {x, ids, gates, w1, w2, int64_t(hidden), int64_t(intermediate), int64_t(group)});
    }
    const int threads = std::min<long>(requested, top);
    using namespace flag_gems_runtime_kai;
    static const auto gemv = kernel(1);
    static const auto pack = torch_kai<decltype(&kai_run_lhs_quant_pack_qai8dxp_f32)>("kai_run_lhs_quant_pack_qai8dxp_f32");
    static const auto packed_size = torch_kai<decltype(&kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32)>("kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32");
    TORCH_CHECK(x.is_contiguous() && x.sizes() == at::IntArrayRef({1, hidden}) &&
                ids.is_contiguous() && gates.is_contiguous() && ids.numel() == top && gates.numel() == top);
    check_weights(w1, 160, 2 * intermediate, hidden);
    check_weights(w2, 160, hidden, intermediate);
    alignas(64) uint8_t lhs[hidden + 64];
    TORCH_CHECK(gemv.mr == 1 && packed_size(1, hidden, 1, gemv.kr, gemv.sr) <= sizeof(lhs) &&
                packed_size(1, intermediate, 1, gemv.kr, gemv.sr) <= intermediate + 64);
    const auto* id = ids.const_data_ptr<int64_t>();
    const auto* weight = gates.const_data_ptr<float>();
    std::array<int, top> order;
    for (int i = 0; i < top; ++i) {
        TORCH_CHECK(id[i] >= 0 && id[i] < w1.size(0), "Expert out of range");
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return id[a] < id[b]; });
    for (int i = 1; i < top; ++i) TORCH_CHECK(id[order[i - 1]] != id[order[i]], "Duplicate expert");
    pack(1, hidden, 1, gemv.kr, gemv.sr, 0, x.const_data_ptr<float>(), hidden * sizeof(float), lhs);
    auto gu = at::empty({top, 2 * intermediate}, x.options());
    auto partial = at::empty({top, hidden}, x.options());
    auto* gu_ptr = gu.data_ptr<float>();
    auto* part_ptr = partial.data_ptr<float>();
    const auto* first = w1.const_data_ptr<uint8_t>();
    const auto* second = w2.const_data_ptr<uint8_t>();
    const auto stride1 = w1.stride(0), stride2 = w2.stride(0);
    constexpr auto limit = std::numeric_limits<float>::max();
    std::exception_ptr failure;
    std::atomic_flag failed = ATOMIC_FLAG_INIT;
#pragma omp parallel num_threads(threads)
    {
        c10::InferenceMode inference_guard;
        at::internal::ThreadIdGuard thread_guard(omp_get_thread_num());
        c10::ParallelGuard parallel_guard(true);
#pragma omp for schedule(static, 1)
        for (int i = 0; i < top; ++i) {
            try {
                gemv.run(1, 2 * intermediate, hidden, group, lhs, first + id[order[i]] * stride1,
                         gu_ptr + i * 2 * intermediate, 2 * intermediate * sizeof(float), sizeof(float), -limit, limit);
                const auto row = gu.narrow(0, i, 1);
                // The gate half is private to this expert and dead after activation.
                auto act = row.narrow(1, 0, intermediate);
                at::silu_(act).mul_(row.narrow(1, intermediate, intermediate));
                alignas(64) uint8_t down_lhs[intermediate + 64];
                auto* dst = part_ptr + i * hidden;
                pack(1, intermediate, 1, gemv.kr, gemv.sr, 0, act.const_data_ptr<float>(),
                     intermediate * sizeof(float), down_lhs);
                gemv.run(1, hidden, intermediate, group, down_lhs, second + id[order[i]] * stride2, dst,
                         hidden * sizeof(float), sizeof(float), -limit, limit);
                for (int j = 0; j < hidden; ++j) dst[j] *= weight[order[i]];
            } catch (...) {
                if (!failed.test_and_set()) failure = std::current_exception();
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    auto out = at::empty_like(x);
    auto* dst = out.data_ptr<float>();
    for (int j = 0; j < hidden; j += 4) {
        auto sum = vdupq_n_f32(0);
        for (int i = 0; i < top; ++i) sum = vaddq_f32(sum, vld1q_f32(part_ptr + i * hidden + j));
        vst1q_f32(dst + j, sum);
    }
    return out;
}
#else
#include <ATen/Parallel.h>
// Host scheduling for the three cached Triton CPU entries.
using Grid = uint32_t;
using SharedInput = void (*)(void*,void*,Grid,Grid,Grid,Grid,Grid,Grid);
using Expert = void (*)(void*,void*,void*,void*,void*,void*,void*,void*,Grid,Grid,Grid,Grid,Grid,Grid);
using Reduce = void (*)(void*,void*,void*,Grid,Grid,Grid,Grid,Grid,Grid);
static SharedInput prepare_input=nullptr;
static Expert expert_program=nullptr;
static Reduce reduce_program=nullptr;
static int64_t common_bytes=0, down_bytes=0;
extern "C" void flag_gems_bind_minicpm5_layer_entries(void *pack,void *expert,void *reduce,int64_t common,int64_t down) {
    prepare_input=reinterpret_cast<SharedInput>(pack);
    expert_program=reinterpret_cast<Expert>(expert);
    reduce_program=reinterpret_cast<Reduce>(reduce);
    common_bytes=common;
    down_bytes=down;
}
static Tensor routed(const Tensor& x,const Tensor& ids,const Tensor& gates,const Tensor& w1,const Tensor& w2) {
    TORCH_CHECK(prepare_input && expert_program && reduce_program && common_bytes>0 && down_bytes>0,"unbound CPU TLE entries");
    TORCH_CHECK(x.is_contiguous() && x.scalar_type()==at::kFloat && x.numel()==2048 &&
                ids.numel()==16 && ids.is_contiguous() && gates.numel()==16 && gates.is_contiguous() &&
                w1.is_contiguous() && w2.is_contiguous() && w1.sizes()==at::IntArrayRef({160,1187840}) &&
                w2.sizes()==at::IntArrayRef({160,606208}),"incompatible expert shape");
    const auto ix=ids.const_data_ptr<int64_t>();const auto g=gates.const_data_ptr<float>();
    std::array<int,16> order;
    for(int i=0;i<16;++i){TORCH_CHECK(ix[i]>=0 && ix[i]<160,"expert ID out of range");order[i]=i;}
    std::sort(order.begin(),order.end(),[&](int a,int b){return ix[a]<ix[b];});
    alignas(64) std::array<int64_t,16> sorted;
    alignas(64) std::array<float,16> weights;
    for(int i=0;i<16;++i){sorted[i]=ix[order[i]];weights[i]=g[order[i]];TORCH_CHECK(!i || sorted[i]!=sorted[i-1],"duplicate expert");}
    auto pad=[](int64_t n){return (n+63)/64*64;};
    auto buf=at::empty({pad(common_bytes)+pad(16*down_bytes)+16*(1024+512+2048)*4},w1.options().dtype(at::kByte));
    auto common=buf.data_ptr<uint8_t>();
    auto hidden=common+pad(common_bytes);
    auto gu=reinterpret_cast<float*>(hidden+pad(16*down_bytes));
    auto act=gu+16*1024;
    auto partial=act+16*512;
    auto out=at::empty_like(x);
    prepare_input(x.data_ptr(),common,0,0,0,1,1,1);
    at::parallel_for(0,16,1,[&](int64_t begin,int64_t end){
        for(auto i=begin;i<end;++i)
            expert_program(common,sorted.data(),w1.data_ptr(),w2.data_ptr(),gu,act,hidden,partial,i,0,0,16,1,1);
    });
    for(int i=0;i<32;++i)reduce_program(partial,weights.data(),out.data_ptr(),i,0,0,32,1,1);
    return out;
}

#endif

static Tensor router(const Tensor& x,const Tensor& w,bool ordered){
    if(!ordered) return at::linear(x,w);
    static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("flag_gems_arm_g32::router_gemv_ordered","raw");
    return callop(op,{x,w});
}
// Decode-only. Keep reference BF16 rounding between the residual, normalization and projections.
// ATen supplies the same FP32 reduction order as the original RMSNorm.
static inline float32x4_t widen4(const BF* p) {
    uint16x4_t u;
    std::memcpy(&u,p,sizeof(u));
    return vreinterpretq_f32_u32(vshll_n_u16(u,16));
}
static inline uint16x4_t narrow4(float32x4_t v) {
    auto u=vreinterpretq_u32_f32(v);
    auto tie=vandq_u32(vshrq_n_u32(u,16),vdupq_n_u32(1));
    auto rounded=vaddq_u32(u,vaddq_u32(vdupq_n_u32(0x7fff),tie));
    auto nan=vcgtq_u32(vandq_u32(u,vdupq_n_u32(0x7fffffff)),vdupq_n_u32(0x7f800000));
    return vshrn_n_u32(vbslq_u32(nan,vdupq_n_u32(0x7fc00000),rounded),16);
}
static inline void store4(BF* p,uint16x4_t v) {std::memcpy(p,&v,sizeof(v));}
static inline float32x4_t asfloat(uint16x4_t b) {return vreinterpretq_f32_u32(vshll_n_u16(b,16));}
static std::tuple<Tensor,Tensor> norm(const Tensor &x,const Tensor &prior,const Tensor &scale,bool fp32){
    const bool add=prior.numel()!=0;
    const auto fopts=x.options().dtype(at::kFloat), bopts=x.options().dtype(at::kBFloat16);
    auto sq=at::empty({1,2048},fopts),res=add?at::empty({1,2048},bopts):x;
    auto result=at::empty({1,2048},fp32?fopts:bopts);
    alignas(64) float v[2048];
    const BF *xp=x.const_data_ptr<BF>(),*rp=add?prior.const_data_ptr<BF>():nullptr;
    auto dst=res.data_ptr<BF>();auto sqp=sq.data_ptr<float>();
    for(int i=0;i<2048;i+=4){
        auto a=widen4(xp+i);
        if(add){a=vaddq_f32(a,widen4(rp+i));store4(dst+i,narrow4(a));}
        vst1q_f32(v+i,a);vst1q_f32(sqp+i,vmulq_f32(a,a));
    }
    // Keep the Torch reduction order. For this fixed width, division by
    // 2048 is an exact binary scale, and the remaining work is scalar.
    const float sum = sq.sum(-1, true).item<float>();
    const float gain = 1.0f / std::sqrt(sum * (1.0f / 2048) + 1e-6f);
    auto sw=scale.const_data_ptr<BF>();auto f=fp32?result.data_ptr<float>():nullptr;
    auto b=fp32?nullptr:result.data_ptr<BF>();
    for(int i=0;i<2048;i+=4){
        auto y=narrow4(vmulq_f32(asfloat(narrow4(vmulq_n_f32(vld1q_f32(v+i),gain))),widen4(sw+i)));
        if(fp32)vst1q_f32(f+i,asfloat(y));else store4(b+i,y);
    }
    return {result,res};
}
static std::array<BF,65536> sigmoid_lut,silu_lut;
static void luts(){
    static const bool ready=[](){
        auto raw=at::empty({65536},at::kBFloat16);
        for(int i=0;i<65536;i++) raw.data_ptr<BF>()[i].x=static_cast<uint16_t>(i);
        auto s=at::sigmoid(raw),u=at::silu(raw);
        std::memcpy(sigmoid_lut.data(),s.const_data_ptr<BF>(),131072);
        std::memcpy(silu_lut.data(),u.const_data_ptr<BF>(),131072);
        return true;
    }(); (void)ready;
}
using Pre=std::tuple<Tensor,Tensor,Tensor,Tensor,Tensor,Tensor>;
static Pre pre(const Tensor& x,const Tensor& r,const Tensor& weight,const Tensor& wq,int64_t threads){
    return flag_gems::arm::invoke_raw([&]() -> Pre {
        auto [h,res]=norm(x,r,weight,true);auto f=proj(h,wq,8704,threads);
        auto opt=x.options().dtype(at::kBFloat16);
        auto q=at::empty({1,32,128},opt),k=at::empty({1,2,128},opt),v=at::empty_like(k);
        auto gate=at::empty({1,4096},opt),out=at::empty_like(q);
        const float* p=f.const_data_ptr<float>();
        auto Q=q.data_ptr<BF>(),G=gate.data_ptr<BF>(),K=k.data_ptr<BF>(),V=v.data_ptr<BF>();
        for(int head=0;head<32;head++)for(int i=0;i<128;i+=4){
            store4(Q+head*128+i,narrow4(vld1q_f32(p+head*256+i)));
            store4(G+head*128+i,narrow4(vld1q_f32(p+head*256+128+i)));
        }
        for(int i=0;i<256;i+=4){store4(K+i,narrow4(vld1q_f32(p+8192+i)));store4(V+i,narrow4(vld1q_f32(p+8448+i)));}
        return {q,k,v,gate,out,res};
    });
}
using Post=std::tuple<Tensor,Tensor>;
static Post post(const Tensor& out,const Tensor& gate,const Tensor& residual,const Tensor& normw,
                 const Tensor& wo,const Tensor& up,const Tensor& down,const Tensor& rw,const Tensor& bias,
                 const Tensor& e1,const Tensor& e2,int64_t threads,bool moe,bool ordered){
    return flag_gems::arm::invoke_raw([&]() -> Post {
        luts();
        auto inp=at::empty({1,4096},out.options().dtype(at::kFloat));
        const auto g=gate.const_data_ptr<BF>(),o=out.const_data_ptr<BF>();auto ip=inp.data_ptr<float>();
        for(int i=0;i<4096;i++)ip[i]=float(BF(float(o[i])*float(sigmoid_lut[g[i].x])));
        auto a=proj(inp,wo,2048,threads).to(at::kBFloat16);
        auto [h,res]=norm(a,residual,normw,true);
        auto logits=moe?router(h,rw,ordered):Tensor();
        int width=moe?512:8192;
        auto gu=proj(h,up,2*width,threads);
        auto mid=at::empty({1,width},h.options());
        const auto gp=gu.const_data_ptr<float>();auto mp=mid.data_ptr<float>();
        for(int i=0;i<width;i++)mp[i]=float(BF(float(silu_lut[BF(gp[i]).x])*float(BF(gp[width+i]))));
        auto shared=proj(mid,down,2048,threads).to(at::kBFloat16);
        if(!moe)return {shared,res};
        auto scores=at::sigmoid(logits);
        auto ids=std::get<1>((scores+bias).topk(16,-1,true,false));
        auto gates=scores.gather(1,ids);gates.div_(gates.sum(-1,true));
        auto expert=routed(h,ids,gates,e1,e2).to(at::kBFloat16);
        auto e=expert.const_data_ptr<BF>();
        auto sh=shared.data_ptr<BF>();
        for(int i=0;i<2048;i+=4){
            const auto scaled=asfloat(narrow4(vmulq_n_f32(widen4(e+i),3.66f)));
            store4(sh+i,narrow4(vaddq_f32(widen4(sh+i),scaled)));
        }
        return {shared,res};
    });
}
static Tensor finalnorm(const Tensor& x,const Tensor& r,const Tensor& w){
    return flag_gems::arm::invoke_raw([&]{return std::get<0>(norm(x,r,w,false));});
}

TORCH_LIBRARY(flag_gems_arm_minicpm5, m) {
    m.def("pre(Tensor x, Tensor res, Tensor weight, Tensor qkv, int threads) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("post(Tensor out, Tensor gate, Tensor residual, Tensor norm, Tensor wo, Tensor up, Tensor down, Tensor router, Tensor bias, Tensor e1, Tensor e2, int threads, bool moe, bool ordered) -> (Tensor, Tensor)");
    m.def("final_norm(Tensor x, Tensor res, Tensor weight) -> Tensor");
}
TORCH_LIBRARY_IMPL(flag_gems_arm_minicpm5, CPU, m) {
    m.impl("pre", pre);
    m.impl("post", post);
    m.impl("final_norm", finalnorm);
}
