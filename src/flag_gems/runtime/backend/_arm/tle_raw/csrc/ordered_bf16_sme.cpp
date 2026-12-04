// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include <arm_sme.h>
#include <omp.h>
#include <cstdint>

// Inputs are transposed 16-row panels, ordered by K modulo the 32 accumulation lanes.
extern "C" __arm_locally_streaming int flag_gems_ordered_sme_width() {
  return svcntsw();
}

__arm_new("za") __arm_locally_streaming static void run_tiles(
    const float* a, const float* w, uint16_t* y, int m, int n, int k, int first, int last) {
  const int mt = m / 16, blocks = k / 32;
  const auto pg = svptrue_b32();
  const auto zero = svdup_f32(0.f);
  for (int tile = first; tile < last; ++tile) {
    int mi = tile % mt, ni = tile / mt;
    int base_a = mi * k * 16, base_w = ni * k * 16;
    // Match the Arm BF16 dot: 32 independent FP32 sums, then the
    // 16/8/4 reductions and finally (lane0 + lane1) + (lane2 + lane3).
    // Store three tiles per worker rather than all 32 partial matrices.
    float partial[3][16 * 16];
    for (int lane = 0; lane < 4; ++lane) {
      for (int half = 0; half < 2; ++half) {
        const int base = (lane + half * 4) * blocks * 16;
        svzero_za();
        for (int g = 0; g < blocks; ++g) {
          int pos = base + g * 16;
#define QW_OP(T, I)                                                      \
  svmopa_za32_f32_m(T,                                                   \
                    pg,                                                  \
                    pg,                                                  \
                    svld1_f32(pg, a + base_a + pos + (I) * blocks * 16), \
                    svld1_f32(pg, w + base_w + pos + (I) * blocks * 16))
          QW_OP(0, 0);
          QW_OP(1, 16);
          QW_OP(2, 8);
          QW_OP(3, 24);
#undef QW_OP
        }
        for (int r = 0; r < 16; ++r) {
          const auto v0 = svread_hor_za32_f32_m(zero, pg, 0, r);
          const auto v1 = svread_hor_za32_f32_m(zero, pg, 1, r);
          const auto v2 = svread_hor_za32_f32_m(zero, pg, 2, r);
          const auto v3 = svread_hor_za32_f32_m(zero, pg, 3, r);
          auto a4 = svadd_f32_x(pg, svadd_f32_x(pg, v0, v1), svadd_f32_x(pg, v2, v3));
          const int idx = r * 16;
          if (!half) {
            svst1_f32(pg, partial[0] + idx, a4);
            continue;
          }
          auto value = svadd_f32_x(pg, svld1_f32(pg, partial[0] + idx), a4);
          if (lane == 0 || lane == 2) {
            svst1_f32(pg, partial[1] + idx, value);
            continue;
          }
          value = svadd_f32_x(pg, svld1_f32(pg, partial[1] + idx), value);
          if (lane == 1) {
            svst1_f32(pg, partial[2] + idx, value);
            continue;
          }
          value = svadd_f32_x(pg, svld1_f32(pg, partial[2] + idx), value);
          auto u = svreinterpret_u32(value);
          auto hi = svlsr_n_u32_x(pg, u, 16);
          auto round = svadd_n_u32_x(pg, svand_n_u32_x(pg, hi, 1), 0x7fffu);
          auto out = svlsr_n_u32_x(pg, svadd_u32_x(pg, u, round), 16);
          auto nan = svcmpuo_f32(pg, value, value);
          out = svsel_u32(nan, svorr_n_u32_x(pg, hi, 0x40u), out);
          auto tail = svwhilelt_b32(ni * 16, n);
          svst1h_u32(tail, y + (mi * 16 + r) * n + ni * 16, out);
        }
      }
    }
  }
}

extern "C" void flag_gems_ordered_bf16(
    const float* a, const float* w, uint16_t* y, int64_t m, int64_t n, int64_t k, int64_t threads) {
  const int jobs = m / 16 * ((n + 15) / 16);
#pragma omp parallel num_threads(threads)
  {
    int tid = omp_get_thread_num(), nw = omp_get_num_threads();
    int begin = jobs * tid / nw, end = jobs * (tid + 1) / nw;
    run_tiles(a, w, y, m, n, k, begin, end);
  }
}
