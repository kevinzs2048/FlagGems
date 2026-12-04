// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// This device function supplies a warp-cooperative operand schedule to the
// Triton kernel. The exported functions have no grid, launch or output store.
using BF2 = __bf16 __attribute__((ext_vector_type(2)));
using BF4 = __bf16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
extern "C" __device__ F4 mad(BF4, BF4, F4) asm("llvm.bi.matrix.mad.f32x4.bf16x4");

__device__ __forceinline__ unsigned dequantize(unsigned byte, BF2 scale) {
    unsigned bits = 0x43004300u | (byte & 15u) | ((byte & 0xf0u) << 12);
    BF2 shifted = __builtin_bit_cast(BF2, bits);
    BF2 origin = __builtin_bit_cast(BF2, 0x43084308u);
    return __builtin_bit_cast(unsigned, __ivcorex_hmul2_bf16(__ivcorex_hsub2_bf16(shifted, origin), scale));
}

template<int K, int Groups>
__device__ __forceinline__ float fragment(uint64_t xp, uint64_t wp, uint64_t sp, int lane) {
    // One warp stages 16 output rows. One 16-byte packet holds a full W4 group.
    __shared__ uint4 packets[Groups][17];
    __shared__ unsigned short scales[Groups][17];
    const auto* x = reinterpret_cast<const __bf16*>(xp);
    const auto* w = reinterpret_cast<const uint4*>(wp);
    const auto* s = reinterpret_cast<const unsigned short*>(sp);
    F4 acc = {};
    for (int first = 0; first < K/32; first += Groups) {
        #pragma unroll
        for (int i = lane; i < 16*Groups; i += 64) {
            int r = i / Groups, g = i % Groups;
            int at = r*(K/32) + first + g;
            packets[g][r] = w[at];
            scales[g][r] = s[at];
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < Groups; ++g) {
            uint4 v = packets[g][lane%16];
            unsigned sb = scales[g][lane%16];
            BF2 scale = __builtin_bit_cast(BF2, sb | (sb << 16));
            int shift = (lane / 16) * 8;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned lo = j ? v.z : v.x, hi = j ? v.w : v.y;
                U2 q = {dequantize((lo >> shift) & 255u, scale), dequantize((hi >> shift) & 255u, scale)};
                __bf16 a = x[(first+g)*32 + 16*j + lane%16];
                BF4 activations = {a,a,a,a};
                acc = mad(activations, __builtin_bit_cast(BF4, q), acc);
            }
        }
        __syncthreads();
    }
    return acc[0];
}
extern "C" __device__ __attribute__((used)) float mr100_w4_gate_fragment(uint64_t x, uint64_t w, uint64_t s, int lane) {
    return fragment<2048,8>(x,w,s,lane);
}
extern "C" __device__ __attribute__((used)) float mr100_w4_down_fragment(uint64_t x, uint64_t w, uint64_t s, int lane) {
    return fragment<512,16>(x,w,s,lane);
}
