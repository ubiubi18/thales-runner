// SPDX-License-Identifier: MIT
// Batch independent projections across consecutive causal positions.
// The reductions for each position follow the one-token order.
#pragma once
#include "cpu.hpp"
#include <memory>
#include <cstring>

namespace bc {
using namespace ax;
using Vec = std::array<float, N>;
using Wide = std::array<float, F>;

inline void prepare(const Linear& w, const float* x, Group* g) {
    for (int i = 0; i < w.ng; i++) {
        float sum = 0;
        for (int j = 0; j < 32; j++) {
            int k = i * G + 2 * j;
            float u = x[k], v = x[k + 1];
            g[i].even[j] = u;
            g[i].odd[j] = v;
            sum += u + v;
        }
        g[i].sum = sum;
    }
}

template <int C>
inline void dot_batch(const uint8_t* q, const Group (&x)[C][F / G], int g, float* values) {
    float32x4_t even[C] = {}, odd[C] = {};
    for (int j = 0; j < 32; j += 8) {
        auto z = vld1_u8(q + j);
        auto a = vmovl_u8(vand_u8(z, vdup_n_u8(15)));
        auto b = vmovl_u8(vshr_n_u8(z, 4));
        auto a0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(a)));
        auto a1 = vcvtq_f32_u32(vmovl_high_u16(a));
        auto b0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b)));
        auto b1 = vcvtq_f32_u32(vmovl_high_u16(b));
        for (int p = 0; p < C; p++) {
            const Group& u = x[p][g];
            even[p] = vfmaq_f32(even[p], a0, vld1q_f32(u.even + j));
            even[p] = vfmaq_f32(even[p], a1, vld1q_f32(u.even + j + 4));
            odd[p] = vfmaq_f32(odd[p], b0, vld1q_f32(u.odd + j));
            odd[p] = vfmaq_f32(odd[p], b1, vld1q_f32(u.odd + j + 4));
        }
    }
    for (int p = 0; p < C; p++)
        values[p] = vaddvq_f32(vaddq_f32(even[p], odd[p]));
}

template <int C, class In, class Out> void linear(const Linear& w, const In* x, Out* y) {
    if constexpr (C == 1) {
        w.apply(x[0].data(), y[0].data());
    } else {
        Group g[C][F / G];
        for (int p = 0; p < C; p++)
            prepare(w, x[p].data(), g[p]);
        for (int r = 0; r < w.m; r++) {
            float acc[C] = {};
            for (int i = 0; i < w.ng; i++) {
                int k = r * w.ng + i;
                float z[C];
                dot_batch<C>(w.q + 32 * k, g, i, z);
                float scale = float(w.scales[k]), bias = float(w.biases[k]);
                for (int p = 0; p < C; p++)
                    acc[p] += scale * z[p] + bias * g[p][i].sum;
            }
            for (int p = 0; p < C; p++)
                y[p][r] = acc[p];
        }
    }
}

using Scores = std::array<float, V>;
} // namespace bc
