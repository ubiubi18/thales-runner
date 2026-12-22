// SPDX-License-Identifier: MIT
// Qwen3-0.6B-Base, short contexts, little-endian ARM64.
#pragma once
#include <arm_neon.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ax {
constexpr int N = 1024, F = 3072, H = 128, L = 28, V = 151936, T = 64, G = 64;
// MLX community Q4 stores scales, offsets and norms as BF16. Read the
// original bytes directly. Extending BF16 to float32 is exact on ARM64.
struct Half {
    uint16_t bits;
    operator float() const {
        uint32_t word = uint32_t(bits) << 16;
        float value;
        __builtin_memcpy(&value, &word, sizeof(value));
        return value;
    }
};
static_assert(sizeof(Half) == 2);
inline void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Group {
    float even[32], odd[32], sum;
};

inline float32x4_t add8(float32x4_t acc, uint8x8_t nibble, const float* x) {
    auto u = vmovl_u8(nibble);
    auto lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u)));
    auto hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u)));
    acc = vfmaq_f32(acc, lo, vld1q_f32(x));
    return vfmaq_f32(acc, hi, vld1q_f32(x + 4));
}
inline float dot64(const uint8_t* q, const Group& x) {
    float32x4_t even = vdupq_n_f32(0), odd = even;
    for (int j = 0; j < 32; j += 8) {
        auto z = vld1_u8(q + j);
        even = add8(even, vand_u8(z, vdup_n_u8(15)), x.even + j);
        odd = add8(odd, vshr_n_u8(z, 4), x.odd + j);
    }
    return vaddvq_f32(vaddq_f32(even, odd));
}

struct Linear {
    int m = 0, ng = 0;
    const uint8_t* q = nullptr;
    const Half *scales = nullptr, *biases = nullptr;

    void apply(const float* x, float* y) const {
        Group g[F / G];
        for (int i = 0; i < ng; i++) {
            float total = 0;
            for (int j = 0; j < 32; j++) {
                int k = i * G + 2 * j;
                float u = x[k], v = x[k + 1];
                g[i].even[j] = u;
                g[i].odd[j] = v;
                total += u + v;
            }
            g[i].sum = total;
        }
        for (int row = 0; row < m; row++) {
            float v = 0;
            for (int i = 0; i < ng; i++) {
                int k = row * ng + i;
                v += float(scales[k]) * dot64(q + 32 * k, g[i]) + float(biases[k]) * g[i].sum;
            }
            y[row] = v;
        }
    }

    void embed(int token, float* out) const {
        require(token >= 0 && token < V, "bad input");
        for (int i = 0; i < N; i++) {
            int k = token * ng + i / G;
            int value = (q[token * N / 2 + i / 2] >> ((i & 1) * 4)) & 15;
            out[i] = value * float(scales[k]) + float(biases[k]);
        }
    }
};

inline void rms(const float* x, float* y, const Half* w, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++)
        sum += x[i] * x[i];
    float scale = 1.f / std::sqrt(sum / n + 1.e-6f);
    for (int i = 0; i < n; i++)
        y[i] = x[i] * scale * float(w[i]);
}
} // namespace ax
