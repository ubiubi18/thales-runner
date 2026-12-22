// SPDX-License-Identifier: MIT
// Greedy completions of one prompt or four equal-length prompts.
#include "runner.hpp"

using namespace run;

template <int B> void complete(int prompt, int steps, int eos) {
    auto model = std::make_unique<Machine>("cache/plain");
    auto scores = std::make_unique<Scores[]>(B);
    KV cache(B, T);
    Vec state[B];
    int ids[B]{};
    for (int i = 0; i < prompt; ++i) {
        for (auto& id : ids)
            require(bool(std::cin >> id), "missing token ID");
        model->body<B, true>(cache, ids, i, state);
    }
    bool done[B]{};
    std::vector<int> answers[B];
    for (int i = 0; i < steps; ++i) {
        model->bank.apply<B>(state, scores.get());
        bool finished = true;
        for (int b = 0; b < B; ++b) {
            ids[b] = best(scores[b]);
            done[b] = done[b] || ids[b] == 151643 || ids[b] == eos;
            if (!done[b]) {
                answers[b].push_back(ids[b]);
                finished = false;
            }
        }
        if (finished || i + 1 == steps)
            break;
        model->body<B, true>(cache, ids, prompt + i, state);
    }
    for (const auto& row : answers) {
        for (int token : row)
            std::cout << token << ' ';
        std::cout << '\n';
    }
}

int main(int argc, char** argv) try {
    require(argc == 5, "expected streams, prompt length, completion length and EOS");
    const int lanes = std::stoi(argv[1]), prompt = std::stoi(argv[2]);
    const int steps = std::stoi(argv[3]), eos = std::stoi(argv[4]);
    require(steps > 0 && steps <= T && prompt > 0 && prompt <= T - steps, "64-token limit");
    require(lanes == 1 || lanes == 4, "expected one or four prompts");
    if (lanes == 1)
        complete<1>(prompt, steps, eos);
    else
        complete<4>(prompt, steps, eos);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
