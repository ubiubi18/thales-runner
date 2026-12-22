// SPDX-License-Identifier: MIT
// Optional experiment. One score per nonzero direction *for this input pair*.
// Only the code geometry can be kept when the activations change.
#pragma once
#include "target.hpp"
#include <map>
#include <numeric>

namespace directions {
using namespace ax;
constexpr int count = 145;
using Table = std::array<float, 256>;

struct Geometry {
    std::array<float, count> dx{}, dy{};
    std::array<uint8_t, 256> id{};
    std::array<float, 256> length{};

    Geometry() {
        std::map<std::pair<int, int>, int> unique;
        // Byte zero has zero length. No division or direction is needed for it.
        for (int code = 1; code < 256; ++code) {
            const int a = code & 15, b = code >> 4;
            const int g = std::gcd(a, b);
            auto key = std::make_pair(a / g, b / g);
            auto [entry, added] = unique.emplace(key, int(unique.size()));
            const int k = entry->second;
            require(k < count, "too many Q4 directions");
            id[code] = k;
            length[code] = float(std::hypot(a, b));
            if (added) {
                const double len = std::hypot(key.first, key.second);
                dx[k] = float(key.first / len);
                dy[k] = float(key.second / len);
            }
            require(std::lround(dx[k] * length[code]) == a && std::lround(dy[k] * length[code]) == b,
                    "direction mismatch");
        }
        require(unique.size() == count, "unexpected direction count");
    }

    void fill(Table& table, float x, float y) const {
        float once[count];
        for (int k = 0; k < count; ++k)
            once[k] = dx[k] * x + dy[k] * y;
        for (int code = 0; code < 256; ++code)
            table[code] = once[id[code]] * length[code];
    }
};

inline float reduce(const uint8_t* codes, const Table* tables) {
    float32x4_t sum{};
    for (int j = 0; j < 32; j += 4) {
        float32x4_t part{tables[j][codes[j]], tables[j + 1][codes[j + 1]], tables[j + 2][codes[j + 2]],
                         tables[j + 3][codes[j + 3]]};
        sum = vaddq_f32(sum, part);
    }
    return vaddvq_f32(sum);
}

inline const Geometry geometry;
inline thread_local std::vector<Table> tables(F / 2);

template <int C, class In, class Out> void linear(const Linear& w, const In* x, Out* y) {
    // Reuse storage between calls. Every distinct input gets fresh scores.
    require(w.ng <= F / G, "unexpected input dimension");
    for (int p = 0; p < C; ++p) {
        Group g[F / G];
        bc::prepare(w, x[p].data(), g);
        for (int i = 0; i < w.ng; ++i)
            for (int j = 0; j < 32; ++j)
                geometry.fill(tables[i * 32 + j], g[i].even[j], g[i].odd[j]);
        auto* output = y[p].data();
        for (int row = 0; row < w.m; ++row) {
            float sum = 0;
            for (int i = 0; i < w.ng; ++i) {
                const int k = row * w.ng + i;
                const float value = reduce(w.q + 32 * k, tables.data() + 32 * i);
                // Each row has its own affine scale and offset for this block of 64.
                sum += float(w.scales[k]) * value + float(w.biases[k]) * g[i].sum;
            }
            output[row] = sum;
        }
    }
}
} // namespace directions
