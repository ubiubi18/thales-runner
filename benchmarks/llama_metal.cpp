// SPDX-License-Identifier: MIT
// Token-ID benchmark against an unmodified llama.cpp library on Apple Metal.
#include <llama.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

using Prompt = std::array<int, 24>;
using Prompts = std::array<Prompt, 12>;
using Tokens = std::array<int, 96>;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static Tokens generate(llama_context* ctx, llama_batch_ext* batch, const Prompts& prompts, int lanes) {
    Tokens answer{};
    llama_memory_t memory = llama_get_memory(ctx);
    for (int base = 0; base < 4; base += lanes) {
        llama_memory_clear(memory, false);
        for (int turn = 0; turn < 3; ++turn) {
            const int start = turn * 4 + base;
            if (turn) {
                for (int lane = 0; lane < lanes; ++lane)
                    check(llama_memory_seq_rm(memory, lane, 16, -1), "cache trim failed");
            }
            for (int step = 0; step < 8; ++step) {
                llama_batch_ext_clear(batch);
                std::array<int, 4> last{};
                for (int lane = 0; lane < lanes; ++lane) {
                    const int row = start + lane;
                    const int first = step ? 23 + step : (turn ? 16 : 0);
                    const int end = step ? first + 1 : 24;
                    for (int pos = first; pos < end; ++pos) {
                        const int token = step ? answer[8 * row + step - 1] : prompts[row][pos];
                        const int index = llama_batch_ext_add_token(batch, lane, token);
                        check(index >= 0, "could not add token");
                        check(llama_batch_ext_set_pos(batch, index, &pos), "invalid position");
                        check(llama_batch_ext_set_output_logits(batch, index, pos + 1 == end),
                              "invalid output selection");
                        last[lane] = index;
                    }
                }
                check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
                for (int lane = 0; lane < lanes; ++lane) {
                    const auto* logits = llama_get_logits_ith(ctx, last[lane]);
                    check(logits != nullptr, "missing logits");
                    answer[8 * (start + lane) + step] =
                        int(std::max_element(logits, logits + 151936) - logits);
                }
            }
        }
    }
    llama_synchronize(ctx);
    return answer;
}

int main(int argc, char** argv) try {
    check(argc == 4, "Expected path to benchmark GGUF, streams and runs");
    const int lanes = std::stoi(argv[2]), runs = std::stoi(argv[3]);
    check((lanes == 1 || lanes == 4) && runs > 0, "invalid stream or run count");
    Prompts prompts{};
    for (auto& row : prompts)
        for (auto& id : row)
            check(bool(std::cin >> id) && id >= 0 && id < 151936, "invalid prompts");
    for (int i = 4; i < 12; ++i)
        check(std::equal(prompts[i].begin(), prompts[i].begin() + 16, prompts[i-4].begin()),
              "expected 16 matching tokens");
    llama_backend_init();
    check(llama_supports_gpu_offload(), "no GPU offload");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto* model = llama_model_load_from_file(argv[1], mp);
    check(model != nullptr, "GGUF load failed");
    check(llama_vocab_n_tokens(llama_model_get_vocab(model)) == 151936, "unexpected vocabulary");
    auto cp = llama_context_default_params();
    cp.n_seq_max = lanes;
    cp.n_ctx = 256 * lanes;
    cp.n_batch = cp.n_ubatch = 128;
    auto* ctx = llama_init_from_model(model, cp);
    check(ctx != nullptr, "context initialization failed");
    auto* batch = llama_batch_ext_init(ctx);
    check(batch != nullptr, "batch initialization failed");
    auto reference = generate(ctx, batch, prompts, lanes);
    std::cout << std::setprecision(10) << "{\"seconds\":[";
    for (int run = 0; run < runs; ++run) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto ids = generate(ctx, batch, prompts, lanes);
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        check(ids == reference, "unstable token output");
        std::cout << (run ? "," : "") << seconds;
    }
    rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "RSS unavailable");
    std::cout << "],\"rss\":" << usage.ru_maxrss << ",\"ids\":[";
    for (size_t i = 0; i < reference.size(); ++i)
        std::cout << (i ? "," : "") << reference[i];
    std::cout << "]}\n";
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
