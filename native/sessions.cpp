// SPDX-License-Identifier: MIT
#include "runner.hpp"
using namespace run;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
long rss() {
    rusage u{};
    require(!getrusage(RUSAGE_SELF, &u), "memory");
    return u.ru_maxrss;
}
struct Trials {
    int ids[3][4][24];
    explicit Trials(const std::string& tag) {
        std::ifstream f("local/" + tag + ".u32", std::ios::binary);
        f.read(reinterpret_cast<char*>(ids), sizeof(ids));
        require(f && f.peek() == EOF, "bad requests");
    }
};
struct Output {
    double prompt = 0, decode = 0, total = 0;
    int skipped = 0;
    int ids[3][4][8]{};
};
template <int B>
Output serve(const Machine& m, KV& cache, const Trials& data, bool keep, Scores* scores) {
    Output ans;
    auto now = Clock::now();
    for (int base = 0; base < 4; base += B) {
        for (int t = 0; t < 3; t++) {
            auto start = Clock::now();
            int skip = 0;
            if (keep && t > 0) {
                for (; skip < 23; skip++) {
                    bool same = true;
                    for (int j = 0; j < B; j++)
                        same &= data.ids[t][base + j][skip] == data.ids[t - 1][base + j][skip];
                    if (!same)
                        break;
                }
                ans.skipped += skip * B;
            }
            Vec a[4];
            int ids[B];
            if constexpr (B == 1) {
                // Serial control is already tiled by four positions during prefill.
                int i = skip;
                for (; i + 4 <= 24; i += 4) {
                    m.body<4, false>(cache, data.ids[t][base] + i, i, i == 20 ? a : nullptr);
                }
                if (i == 24)
                    a[0] = a[3];
                for (; i < 24; i++)
                    m.body<1, false>(cache, data.ids[t][base] + i, i, i == 23 ? a : nullptr);
            } else {
                for (int i = skip; i < 24; i++) {
                    for (int j = 0; j < B; j++)
                        ids[j] = data.ids[t][base + j][i];
                    m.body<B, true>(cache, ids, i, i == 23 ? a : nullptr);
                }
            }
            for (int step = 0; step < 8; step++) {
                if (step)
                    m.body<B, true>(cache, ids, 23 + step, a);
                m.bank.apply<B>(a, scores);
                for (int j = 0; j < B; j++) {
                    ids[j] = best(scores[j]);
                    ans.ids[t][base + j][step] = ids[j];
                }
                if (!step) {
                    ans.prompt += elapsed(start);
                    start = Clock::now();
                }
            }
            ans.decode += elapsed(start);
        }
    }
    ans.total = elapsed(now);
    return ans;
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected one or four streams");
        const int b = std::stoi(argv[1]), cap = 32;
        require(b == 1 || b == 4, "invalid stream count");
        const std::string name = "plain", task = "follow";
        constexpr bool touch = true, keep = true;
        auto init = Clock::now();
        auto m = std::make_unique<Machine>("cache/" + name);
        auto scores = std::make_unique<Scores[]>(b);
        KV kv(b, cap, touch);
        Trials data(task);
        // Page in weights and exercise kernels, then restart all positions at zero.
        Vec state[4];
        int ids[4];
        for (int i = 0; i < 4; i++)
            ids[i] = data.ids[0][i][0];
        if (b == 4) {
            m->body<4, true>(kv, ids, 0, state);
            m->bank.apply<4>(state, scores.get());
        } else {
            m->body<4, false>(kv, data.ids[0][0], 0, state);
            m->bank.apply<1>(state, scores.get());
        }
        double setup = elapsed(init);
        auto ans = b == 1 ? serve<1>(*m, kv, data, keep, scores.get())
                          : serve<4>(*m, kv, data, keep, scores.get());
        require(ans.skipped == ((keep && task == "follow") ? 128 : 0), "skipped tokens");
        auto peak = rss();
        std::cout << std::fixed << std::setprecision(5) << "{\"model\":\"" << name
                  << "\",\"batch\":" << b << ",\"capacity\":" << cap << ",\"touch\":" << touch
                  << ",\"reuse\":" << keep << ",\"skipped\":" << ans.skipped
                  << ",\"setup_ms\":" << setup << ",\"first_ms\":" << ans.prompt
                  << ",\"decode_ms\":" << ans.decode << ",\"total_ms\":" << ans.total
                  << ",\"rss\":" << peak << ",\"kv\":" << kv.items * sizeof(float) << ",\"ids\":[";
        bool first = true;
        for (auto& turns : ans.ids)
            for (auto& seq : turns)
                for (int token : seq) {
                    if (!first)
                        std::cout << ",";
                    first = false;
                    std::cout << token;
                }
        std::cout << "]}" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
