// SPDX-License-Identifier: MIT
// Short-context Qwen3 inference on one or four independent streams.
#pragma once
#include "target.hpp"
#ifdef THALES_DIRECTIONS
#include "directions.hpp"
#endif
#include <chrono>
#include <sys/resource.h>
#include <iostream>
#include <iomanip>
#include <limits>

namespace run {
using namespace ax;
using bc::Scores;
using bc::Vec;
using bc::Wide;
#ifdef THALES_DIRECTIONS
using directions::linear;
#else
using bc::linear;
#endif
struct Mapped {
    std::ifstream index;
    uint64_t size = 0, count = 0;
    const uint8_t* bytes = nullptr;
    explicit Mapped(const std::string& base) : index(base + ".idx", std::ios::binary) {
        char magic[8] = {};
        index.read(magic, 8);
        auto word = [&](uint64_t& n) { index.read(reinterpret_cast<char*>(&n), 8); };
        uint64_t rotated = 0;
        word(size);
        word(rotated);
        word(count);
        require(index && std::string(magic, 8) == "AXINDEX1" && !rotated && count == 704 &&
                    size > 300000000 && size < 350000000,
                "bad index");
        int fd = open((base + ".safetensors").c_str(), O_RDONLY);
        require(fd >= 0, "missing weights");
        struct stat st{};
        if (fstat(fd, &st) == 0 && uint64_t(st.st_size) == size)
            bytes = static_cast<const uint8_t*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        require(bytes && bytes != MAP_FAILED, "mmap failure");
    }
    Mapped(const Mapped&) = delete;
    ~Mapped() { munmap(const_cast<uint8_t*>(bytes), size); }
    template <typename S> const S* read(size_t n) {
        uint64_t offset = 0;
        index.read(reinterpret_cast<char*>(&offset), 8);
        require(index && count && offset % alignof(S) == 0 && offset < size &&
                    n <= (size - offset) / sizeof(S),
                "bad byte range");
        --count;
        return reinterpret_cast<const S*>(bytes + offset);
    }
    Linear matrix(int m, int d) {
        Linear w;
        w.m = m;
        w.ng = d / G;
        w.q = read<uint8_t>(size_t(m) * d / 2);
        w.scales = read<Half>(m * w.ng);
        w.biases = read<Half>(m * w.ng);
        return w;
    }
};
struct Block {
    const Half *norm, *ff, *qn, *kn;
    Linear q, k, v, o, gate, up, down;
    void init(Mapped& f) {
        norm = f.read<Half>(N);
        ff = f.read<Half>(N);
        qn = f.read<Half>(H);
        kn = f.read<Half>(H);
        q = f.matrix(2 * N, N);
        k = f.matrix(N, N);
        v = f.matrix(N, N);
        o = f.matrix(N, 2 * N);
        gate = f.matrix(F, N);
        up = f.matrix(F, N);
        down = f.matrix(N, F);
    }
};
struct Bank {
    Linear embedding;
    void init(Mapped& f) { embedding = f.matrix(V, N); }
    void embed(int token, float* z) const { embedding.embed(token, z); }
    template <int C> void apply(const Vec* x, Scores* dest) const { linear<C>(embedding, x, dest); }
};
struct KV {
    int streams, capacity;
    size_t items;
    std::unique_ptr<float[]> buf;
    KV(int lanes, int cap, bool touch = false)
        : streams(lanes), capacity(cap), items(size_t(lanes) * L * 2 * cap * N), buf(new float[items]) {
        require((lanes == 1 || lanes == 4) && cap >= 32 && cap <= 4096, "capacity");
        if (touch)
            std::fill_n(buf.get(), items, 0.f);
    }
    float* at(int slot, int layer, int which) {
        return buf.get() + ((slot * L + layer) * 2 + which) * size_t(capacity) * N;
    }
};
struct Machine {
    Mapped file;
    Bank bank;
    Block layers[L];
    const Half* norm;
    float co[T][H / 2], si[T][H / 2];
    explicit Machine(const std::string& base) : file(base) {
        bank.init(file);
        for (auto& layer : layers)
            layer.init(file);
        norm = file.read<Half>(N);
        require(!file.count && file.index.peek() == EOF, "index suffix");
        for (int t = 0; t < T; t++)
            for (int j = 0; j < H / 2; j++) {
                double phase = t * std::pow(1.e6, -2. * j / H);
                co[t][j] = std::cos(phase);
                si[t][j] = std::sin(phase);
            }
    }
    void rotate(float* a, int t, const Half* g) const {
        rms(a, a, g, H);
        for (int j = 0; j < H / 2; j++) {
            float u = a[j], v = a[j + H / 2];
            a[j] = u * co[t][j] - v * si[t][j];
            a[j + H / 2] = u * si[t][j] + v * co[t][j];
        }
    }
    void attend(const Block& b, float* keys, const float* vals, int t, float* query, float* y) const {
        for (int h = 0; h < 8; h++)
            rotate(keys + t * N + h * H, t, b.kn);
        for (int h = 0; h < 16; h++) {
            float* z = query + h * H;
            rotate(z, t, b.qn);
            int start = (h / 2) * H;
            float score[T];
            for (int j = 0; j <= t; j++) {
                const float* k = keys + j * N + start;
                float dot = 0;
                for (int i = 0; i < H; i++)
                    dot += z[i] * k[i];
                score[j] = dot / std::sqrt(float(H));
            }
            float high = *std::max_element(score, score + t + 1);
            float sum = 0;
            for (int j = 0; j <= t; j++)
                sum += (score[j] = std::exp(score[j] - high));
            auto* out = y + h * H;
            std::fill_n(out, H, 0.f);
            for (int j = 0; j <= t; j++) {
                float weight = score[j] / sum;
                const auto* value = vals + j * N + start;
                for (int i = 0; i < H; i++)
                    out[i] += weight * value[i];
            }
        }
    }
    // A tile contains adjacent positions of one request or the same position of four requests.
    template <int C, bool across> void body(KV& cache, const int* ids, int start, Vec* last) const {
        static_assert(C == 1 || C == 4);
        require(start >= 0 && start + (across ? 1 : C) <= std::min(T, cache.capacity) &&
                    (!across || cache.streams >= C),
                "cache bounds");
        Vec x[C], a[C], k[C], v[C];
        std::array<float, 2 * N> q[C], y[C];
        Wide g[C], u[C];
        for (int p = 0; p < C; p++)
            bank.embed(ids[p], x[p].data());
        for (int i = 0; i < L; i++) {
            const Block& b = layers[i];
            for (int p = 0; p < C; p++)
                rms(x[p].data(), a[p].data(), b.norm, N);
            linear<C>(b.q, a, q);
            linear<C>(b.k, a, k);
            linear<C>(b.v, a, v);
            for (int p = 0; p < C; p++) {
                int t = start + (across ? 0 : p);
                auto key = cache.at(across ? p : 0, i, 0), value = cache.at(across ? p : 0, i, 1);
                std::copy_n(k[p].data(), N, key + t * N);
                std::copy_n(v[p].data(), N, value + t * N);
                attend(b, key, value, t, q[p].data(), y[p].data());
            }
            linear<C>(b.o, y, a);
            for (int p = 0; p < C; p++) {
                for (int j = 0; j < N; j++)
                    x[p][j] += a[p][j];
                rms(x[p].data(), a[p].data(), b.ff, N);
            }
            linear<C>(b.gate, a, g);
            linear<C>(b.up, a, u);
            for (int p = 0; p < C; p++)
                for (int j = 0; j < F; j++)
                    g[p][j] = u[p][j] * g[p][j] / (1.f + std::exp(-g[p][j]));
            linear<C>(b.down, g, a);
            for (int p = 0; p < C; p++)
                for (int j = 0; j < N; j++)
                    x[p][j] += a[p][j];
        }
        if (last)
            for (int p = 0; p < C; p++)
                rms(x[p].data(), last[p].data(), norm, N);
    }
};
inline int best(const Scores& row) {
    return int(std::max_element(row.begin(), row.end()) - row.begin());
}
} // namespace run
