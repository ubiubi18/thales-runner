# Thales Runner

> **AI-assisted research · No guarantees**
>
> We use AI tools to help write code, design experiments and interpret results. Mistakes can slip through at any stage. We cannot guarantee correctness, performance or reproducibility. Review the code and verify the results on your own hardware before relying on them.

**One calculation for three words. One byte for three weights.**

Thales Runner explores how geometry could make language models smaller and faster on everyday computers.

- **[Thales points](#thales-logic-explained-with-a-poem)** mark directions on a circle. When three words use the same input and their weight arrows point the same way, we can calculate one score and scale it for all three.
- **[The Thales globe](#the-thales-globe)** takes that idea into 3D. In a tiny model trained to use the globe, one byte can select three weights. Its six-sphere archive was **76.5% smaller** than the expanded integer model and restored every byte exactly.

**The tradeoff.** Looking up directions can cost more time and memory than doing the math directly. Restricting weights to the globe can hurt accuracy. Our fastest GPU runs below used direct arithmetic.

**[Research plan](RESEARCH_PLAN.md)** · [Supported models and hardware](#compatibility-and-limits) · [CPU and GPU experiments](RESEARCH_PLAN.md#4-cpu-and-gpu-research) · [How we measure progress](RESEARCH_PLAN.md#7-pursuing-the-goal)

**Watch the geometry** · [The circle and the poem](#thales-logic-explained-with-a-poem) · [The globe and the tiny language model](#the-thales-globe) · [Research outlook for personal models](#training-for-your-own-task)

## Results on an M1 Max

These benchmarks use the MLX Community Qwen3-0.6B Base four-bit checkpoint. Each run returns the generated token IDs so you can check the outputs.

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

## Compatibility and limits

| Current support | Details |
|---|---|
| Model | Qwen3-0.6B in MLX affine Q4 format. The Thales Q4 checkpoint is private on Hugging Face while research continues. It uses [its own CPU runner](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/qwen3-thales). |
| Hardware | Apple Silicon Macs with a native C++ CPU path or an Apple GPU using Metal through MLX. Benchmarks were recorded on an M1 Max. |
| Generation | Greedy decoding for one prompt or four prompts of equal token length. Each sequence can contain up to 64 tokens including the completion. |

Both paths read the same compatible `model.safetensors` directly without conversion or retraining. Direction lookup is experimental.

- The reader validates all 704 tensor names, shapes, storage types, alignments and byte ranges, the Qwen3 configuration, and the tokenizer checksum. It accepts the ordinary MLX affine four-bit layout with BF16 scales, group size 64 and tied embeddings. `--inspect` works without a Mac.
- The [Base](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit), [instruction](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) and [DWQ](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit-DWQ) checkpoints passed the layout check. Only Base is used in the GPU tables.
- The CPU implementation compiles in a temporary directory on every invocation. `--device auto` prefers Metal when available. It does not time the devices first.
- This release targets Apple Silicon. Other model sizes, general GGUF inference, CUDA, ROCm, long conversations and serving over a network are outside its scope.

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

> The moon is up, the stars are bright. <br>
> I close my eyes and say good ____.

A tiny model learned from [12 short poems](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/reproduce/poem/poems.tsv). It has six possible endings. Three of them share the same two clues. Can we score all three with one sum?

![The moving point forms a right angle. One arrow gives sight, night and light scores of 10, 20 and 30. A phrase bonus puts night ahead at 45.](assets/circle-poem.gif)

<details>
<summary>Follow the three steps side by side</summary>

<p align="center">
  <img src="assets/05-right-angle.gif" width="32%" alt="Thales circle with a right angle, steps 3 and 4 and a diagonal of length 5">
  <img src="assets/06-one-direction.gif" width="32%" alt="Sight, night and light point the same way, with lengths 5, 10 and 15">
  <img src="assets/08-three-scores.gif" width="32%" alt="One calculation gives 10, doubling and tripling give 20 and 30">
</p>

</details>

**Where the circle comes in.** Draw a line across a circle through its center. Connect its ends to a third point anywhere else on the rim. The corner you just made is always a right angle. That is Thales’ theorem. Pythagoras then tells us that three steps right and four up make a diagonal five steps long, since `3² + 4² = 5²`.

**Where the saving comes in.** Suppose the two clues from our poem are worth 2 and 1. The first arrow scores `3 × 2 + 4 × 1 = 10`. All three arrows point the same way. Double the arrow and its score doubles. Triple it and the score triples.

| Possible ending | Arrow | Length | Score for the same two clues |
|---|---|---:|---:|
| sight | (3, 4) | 5 | 10 |
| night | (6, 8) | 10 | 2 × 10 = 20 |
| light | (9, 12) | 15 | 3 × 10 = 30 |

Why does **night** win? The model learned that “say good” goes with “night”. A hand-set 25-point phrase bonus takes its score from 20 to 45. The model was designed to share directions. **Linearity** lets us reuse the sum for the same input.

The six-word scorer made the same choices across **1,701 combinations**. On the four-poem panel it scored choices **5.9% faster** using shared sums. That timing covers scoring with the clues already supplied. [Train it yourself and check the timings.](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/poem)

## The Thales globe

Spin the circle around its diameter. The rim sweeps out a sphere. Pick any point on the surface away from the two ends and join it to both ends. The angle there is still 90°.

![A right triangle rotates around a diameter. A box touches the globe at eight corners. One byte selects three signed weights and six radii share one direction.](assets/thales-globe.gif)

We trained a tiny model to predict the next character in Shakespeare. Some groups of three weights can be stored as **one byte**. Five bits pick a box and three bits pick a corner. In the first six-sphere layout, `01001 011` selects `(16, −28, −16)`.

Try the input `(2, 1, −1)`. The shortest arrow `(8, −14, −8)` scores `16 − 14 + 8 = 10`. The chosen corner is twice as far along the same line, so it scores 20. Six lengths give six scores from 10 to 60.

**What worked?** One six-sphere archive restored all **110,203 bytes** of the trained integer model from **25,885 bytes**. Across eight runs, the rebalanced version sampled characters **1.73× as fast** as its expanded version with the same cache. A Cartesian grid ran just as fast and predicted better.

[Explore the measurements and reproduce the model](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/thales-spheres) · [Open the longer animation](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/assets/findings/six-spheres.gif)

## What happens in Qwen3?

Two four-bit codes fit in one byte. Of the 256 possible pairs, one is zero and the rest fall on 145 distinct directions. The [Metal experiment](metal_directions.py) reduces each pair to its smallest integer arrow plus a multiplier. For example, `(6, 8)` becomes `2 × (3, 4)`. It computes the direction scores once per input pair and looks up the results across output rows. Each group of 64 weights still needs its own scale and offset.

Doing fewer multiplications can cost more time. Building and reading tables takes memory traffic, and floating-point rounding can change a close prediction. We keep lookup optional. Try `--device cpu --kernel directions`, `--device metal --kernel metal-head` for the vocabulary projection, or `--device metal --kernel metal-all` for all eligible projections. [See the measured costs](BENCHMARKS.md#direction-lookup).

Our default CPU path reads packed weights across multiple requests. Our default Metal path submits dependent greedy steps without waiting for Python after every token. Both reuse identical prompt prefixes in the benchmark. These are separate optimizations from the circle experiment.

## Training for your own task

**Research outlook.** We want you to be able to teach a small Qwen or DeepSeek model your own specialty using examples you choose locally. For example, a bicycle mechanic could train on repair notes and test whether the model writes clearer troubleshooting instructions for new problems.

We plan to compare a small removable adapter, conventional fine-tuning and retraining with shared Thales directions. We will measure how long learning takes and how quickly the resulting model answers, alongside its quality on the specialty and on general tasks. This release runs inference only. [See the proposed training experiments.](RESEARCH_PLAN.md#local-adaptation-and-retraining)

## Origin and license

We developed this runner from the [Thales Atlas Compiler experiments](https://github.com/ubiubi18/thales-atlas-compiler). The [MIT license](LICENSE) covers the runner and the original illustrations. Model weights and tokenizer files are downloaded separately. See the [Qwen3-0.6B-Base model card and license](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and the [MLX Community conversion](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit) for the model’s origin and terms.
