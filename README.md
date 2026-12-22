# Thales Runner

**Run one Qwen3 checkpoint on an Apple Silicon CPU or GPU. Check what got faster, what used less memory and which answers changed.**

**[Read the Qwen and DeepSeek research plan](RESEARCH_PLAN.md)** · [Five hypotheses](RESEARCH_PLAN.md#3-five-hypotheses) · [CPU and GPU experiments](RESEARCH_PLAN.md#4-cpu-and-gpu-research) · [How we measure progress](RESEARCH_PLAN.md#7-pursuing-the-goal)

Thales Runner reads compatible four-bit MLX weights directly. Keep the same `model.safetensors` and switch between a native C++ CPU reader, Apple Metal through MLX, and experimental direction lookup. No retraining or weight conversion is required for these paths.

This is a research runner for **Qwen3-0.6B, short prompts and greedy decoding**. It supports one request or four equal-length requests together. Every benchmark returns the actual generated token IDs so you can check the answers yourself.

## Results on an M1 Max

**Same 96 generated tokens, 46.2% more throughput with four streams.** In our [matched FP32 comparison](BENCHMARKS.md#fp32-control), Thales generated 514.15 tokens/s versus 351.64 through the general MLX-LM API. With one stream the gain was 24.9%, from 195.06 to 243.69 tokens/s. The four-bit file stayed unchanged. Run this mode with `--device metal --precision fp32`.

### Default GPU settings

The default Metal path uses BF16 scales. We also included llama.cpp using a verified repack of the same four-bit values. The fastest Thales path uses MLX with a specialized schedule. The [experimental direction tables](BENCHMARKS.md#direction-lookup) made this workload slower.

| Apple GPU path | 1 stream, tokens/s | 4 streams, tokens/s | Peak process MiB, 1 / 4 | Same token IDs as Thales, 1 / 4 |
|---|---:|---:|---:|---:|
| **Thales direct** | **235.17** | **495.10** | 425 / 426 | reference |
| MLX-LM generator | 188.91 | 349.84 | 425 / 426 | 94/96 · 90/96 |
| Synchronous MLX loop | 143.44 | 442.03 | 425 / 425 | 96/96 · 96/96 |
| llama.cpp Metal | 182.10 | 460.26 | 491 / 579 | 92/96 · 96/96 |

Each session runs 12 requests and produces 96 tokens. The four-stream figure is total throughput. This table uses 12 timed sessions per configuration across four processes. The FP32 comparison uses nine sessions across three processes. Speed uses median elapsed time including prompt processing. Memory is the median process peak. Pre-launch GPU utilization ranged from 10% to 48% in this table and 10% to 28% in the FP32 test. Different background loads can affect speed.

At default precision, Thales delivered **24.5% and 41.5% more tokens/s** than MLX-LM’s general generator with one and four streams. Against llama.cpp the margins were **29.1% and 7.6%**. The four-stream comparison with llama.cpp split 2–2 in a [separate heavy-load test](BENCHMARKS.md#clean-installation-under-heavy-gpu-load).

**Do the answers match?** The default GPU paths sometimes picked different tokens. With FP32 enabled, Thales and both MLX controls matched all 96 native CPU output IDs with one and four streams. This checks output agreement. It cannot tell us which answer is more accurate.

[See timing ranges, RAM, exact output comparisons and reproduction commands](BENCHMARKS.md) · [Default runs](results/gpu-lighter.json) · [FP32 runs](results/gpu-fp32-lighter.json)

A separate [CPU comparison](BENCHMARKS.md#cpu-reference) found **2.28× the throughput for one stream and 3.12× for four** against MLX-LM forced onto the CPU in FP32. The native process used 47% and 46% less peak resident memory, respectively. All 96 token positions matched. These are single pairs from the original study. They say little about other optimized CPU engines.

## Try it

Use a native Apple Silicon terminal with Python 3.11+ and the Xcode Command Line Tools. The CPU benchmark itself uses the Python standard library and `clang++`. Raw text needs `tokenizers`. GPU runs need `mlx` and `mlx-lm`. We tested the versions below with Python 3.13.

```sh
git clone https://github.com/ubiubi18/thales-runner.git
cd thales-runner
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tokenizers==0.23.3 mlx==0.33.0 mlx-lm==0.32.2
```

Download the [pinned MLX Community Base checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7) or use your own compatible local directory.

```sh
url=https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/resolve/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7
mkdir -p models/base
for file in config.json tokenizer.json model.safetensors; do
  curl -fL "$url/$file" -o "models/base/$file" || break
done
model=models/base/model.safetensors
python thales_runner.py "$model" --inspect
python thales_runner.py "$model" --prompt 'The capital of France is' --tokens 4
```

The Base checkpoint completed that prompt with `Paris, and the` on our Mac. It predicts what comes next in raw text. It does not apply a chat template.

Try four prompts in a single batch. They must have equal lengths **after tokenization**.

```sh
python thales_runner.py "$model" --device metal --tokens 4 \
  --prompt 'The capital of France is' --prompt 'The capital of Germany is' \
  --prompt 'The capital of Italy is' --prompt 'The capital of Spain is'
```

### Compare the same 12 requests

```sh
python thales_runner.py "$model" --device cpu --streams 1
python thales_runner.py "$model" --device cpu --streams 4
python thales_runner.py "$model" --device metal --streams 4 --runs 3
python thales_runner.py "$model" --device metal --kernel mlx-lm --streams 4 --runs 3
python thales_runner.py "$model" --device metal --precision fp32 --streams 4 --runs 3
python thales_runner.py "$model" --device metal --kernel mlx-lm --precision fp32 --streams 4 --runs 3
```

Compare `token_sha256` across outputs. Equal hashes mean the 96 generated token IDs matched in this test. `peak_process_mib` measures peak resident process memory. `peak_mlx_mib` measures allocations tracked by MLX. The counters overlap on unified memory, so keep them separate. [Reproduce the full comparison with llama.cpp](BENCHMARKS.md).

## Thales logic, explained with a poem

Imagine a tiny AI finishing a rhyme. It has three possible words. Each word gets an arrow drawn with two numbers. The numbers tell you how many steps to walk right and how many to walk up.

<p align="center">
  <img src="assets/05-right-angle.gif" width="32%" alt="Thales circle with a right angle, steps 3 and 4 and a diagonal of length 5">
  <img src="assets/06-one-direction.gif" width="32%" alt="Sight, night and light point the same way, with lengths 5, 10 and 15">
  <img src="assets/08-three-scores.gif" width="32%" alt="One calculation gives 10, doubling and tripling give 20 and 30">
</p>

**Where the circle comes in.** Draw a line across a circle through its center. Connect its ends to a third point anywhere else on the rim. The corner you just made is always a right angle. That is Thales’ theorem. Pythagoras then tells us that three steps right and four up make a diagonal five steps long, since `3² + 4² = 5²`.

**Where the saving comes in.** Suppose the two clues from our poem are worth 2 and 1. The first arrow scores `3 × 2 + 4 × 1 = 10`. All three arrows point the same way. Double the arrow and its score doubles. Triple it and the score triples.

| Possible ending | Arrow | Length | Score for the same two clues |
|---|---|---:|---:|
| sight | (3, 4) | 5 | 10 |
| night | (6, 8) | 10 | 2 × 10 = 20 |
| light | (9, 12) | 15 | 3 × 10 = 30 |

The circle helps us see direction and length. The rule that lets us reuse a score is **linearity**. Once the input changes we have to calculate the score again. These words and numbers illustrate the arithmetic. They are a toy example, separate from the Qwen3 benchmark.

### What the computer actually does

Two four-bit codes fit in one byte. Of the 256 possible pairs, one is zero and the rest fall on 145 distinct directions. The [Metal experiment](metal_directions.py) reduces each pair to its smallest integer arrow plus a multiplier. For example, `(6, 8)` becomes `2 × (3, 4)`. It computes the direction scores once per input pair and looks up the results across output rows. Each group of 64 weights still needs its own scale and offset.

Doing fewer multiplications can cost more time. Building and reading tables takes memory traffic, and floating-point rounding can change a close prediction. We keep lookup optional. Try `--device cpu --kernel directions`, `--device metal --kernel metal-head` for the vocabulary projection, or `--device metal --kernel metal-all` for all eligible projections. [See the measured costs](BENCHMARKS.md#direction-lookup).

Our default CPU path reads packed weights across multiple requests. Our default Metal path submits dependent greedy steps without waiting for Python after every token. Both reuse identical prompt prefixes in the benchmark. These are separate optimizations from the circle experiment.

## Compatibility and limits

- The reader validates all 704 tensor names, shapes, storage types, alignments and byte ranges, the Qwen3 configuration, and the tokenizer checksum. It accepts the ordinary MLX affine four-bit layout with BF16 scales, group size 64 and tied embeddings. `--inspect` works without a Mac.
- The [Base](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit), [instruction](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) and [DWQ](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit-DWQ) checkpoints passed the layout check. Only Base is used in the GPU tables.
- Each prompt plus generated text must fit in 64 tokens. The CPU implementation compiles in a temporary directory on every invocation. `--device auto` prefers Metal when available. It does not time the devices first.
- This release targets Apple Silicon. Other model sizes, general GGUF inference, CUDA, ROCm, long conversations and serving over a network are outside its scope.

## Origin and license

We developed this runner from the [Thales Atlas Compiler experiments](https://github.com/ubiubi18/thales-atlas-compiler). The [MIT license](LICENSE) covers the runner and the original illustrations. Model weights and tokenizer files are downloaded separately. See the [Qwen3-0.6B-Base model card and license](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and the [MLX Community conversion](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit) for the model’s origin and terms.
