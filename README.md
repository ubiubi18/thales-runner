# Thales Runner

Run **Qwen3-0.6B** on an Apple Silicon CPU or GPU. Compare speed, memory and generated tokens using the same MLX affine four-bit weights. The runner supports greedy decoding with one or four streams and a **64-token limit** per sequence.

[Try it](#try-it) · [Compatibility](#compatibility-and-limits) · [Benchmarks](BENCHMARKS.md) · [Research plan](RESEARCH_PLAN.md) · [Review discussion](https://github.com/ubiubi18/thales-runner/issues/1) · [Claim archive](CLAIMS.md)

## What helped

**Scheduling saved time on short replies. Looking up directions cost time.** On an M1 Max, our direct Metal loop finished a four-stream replay in **187 ms** against **273 ms** for the MLX-LM generator. Both returned the same 96 tokens in the FP32 comparison. The [fast loop](metal.py) queues work and reads back eight tokens together. It uses no geometric lookup.

For related requests on the CPU, reuse the identical part of each prompt and unpack each row of weights once for a batch. In a separate [Base Q4 comparison](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/reproduce/qwen3-thales/DIRECTIONS.md#which-shortcut-paid-for-itself), four requests together with prefix reuse delivered 14.85 tokens/s. Keeping the prefix but running serially gave 10.97. Batching without saving the prefix gave 10.24.

## Results on an M1 Max

The short replay contains 12 requests from four conversations. Each request has 24 input tokens and eight generated tokens. Both sides reuse 128 prefix positions across the replay. Times include prompt processing and collecting the answers after warm-up. They exclude loading and compilation. Four-stream rates are totals.

| Test on public MLX Community Qwen3-0.6B-Base Q4 | One stream, tokens/s | Four streams, tokens/s | Matching positions out of 96, one / four |
|---|---:|---:|---:|
| [Direct vs MLX-LM API, FP32](BENCHMARKS.md#fp32-control) | 243.69 vs 195.06 | 514.15 vs 351.64 | 96 / 96 |
| [Queued vs synchronous, same FP32 loop](BENCHMARKS.md#fp32-control) | 243.69 vs 130.31 | 514.15 vs 456.45 | 96 / 96 |
| [Direct vs lookup on all eligible projections, BF16](BENCHMARKS.md#direction-lookup) | 235.34 vs 45.46 | 502.40 vs 50.59 | 93 / 94 |

**How far does that result travel?** The four-stream FP32 advantage over the API was 46.2% in throughput or 31.6% less elapsed time. Changing only synchronization gave a smaller 12.6% throughput gain. Under heavy load, synchronous execution won that comparison. These tests establish no general memory saving or improvement in answer quality.

**The short-reply advantage faded.** A [length comparison](BENCHMARKS.md#reply-length) used four new prompts without prefix reuse. By 128 output tokens the uncertainty intervals included a tie. At 512 the direct loop delivered **8.7% fewer tokens/s** than MLX-LM with four streams. A [repeat at 512](BENCHMARKS.md#cache-growth-at-512-tokens) found a smaller, uncertain gap. Increasing cache growth from 64 to 256 positions raised peak MLX allocation by 22% without a clear speed gain. Both tests used a research extension. This release limits each sequence to 64 tokens.

### Default GPU settings

At the default BF16 precision, direct and MLX-LM agreed at 94/96 positions with one stream and 90/96 with four. Compare FP32 first when checking outputs. The [benchmark record](BENCHMARKS.md) covers 468 timed repetitions of the short workload, including [llama.cpp and memory](BENCHMARKS.md#lower-gpu-load), [GPU load](BENCHMARKS.md#how-much-did-load-matter) and [the separate CPU control](BENCHMARKS.md#cpu-reference).

> **AI-assisted research.** We use AI tools to develop and review these experiments. Performance and numerical agreement depend on the workload, software and hardware. Verify them before relying on a result.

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

**Teaching example.** We deliberately gave a tiny model proportional weights. The fast Qwen3 loop above uses a different technique.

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

**Why the score can be reused.** Suppose the two clues from our poem are worth 2 and 1. The first arrow scores `3 × 2 + 4 × 1 = 10`. All three arrows point the same way. Double the arrow and its score doubles. Triple it and the score triples.

| Possible ending | Arrow | Length | Score for the same two clues |
|---|---|---:|---:|
| sight | (3, 4) | 5 | 10 |
| night | (6, 8) | 10 | 2 × 10 = 20 |
| light | (9, 12) | 15 | 3 × 10 = 30 |

Why does **night** win? The model learned that “say good” goes with “night”. A hand-set 25-point phrase bonus takes its score from 20 to 45. Doubling the weights doubles the score for the same inputs. That property is called **linearity**. It works for arrows of any length.

The six-word scorer made the same choices across **1,701 combinations**. On the four-poem panel it scored choices **5.9% faster** using shared sums. That timing covers scoring with the clues already supplied. [Train it yourself and check the timings.](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/poem)

## The Thales globe

Spin the circle around its diameter. The rim sweeps out a sphere. Pick any point on the surface away from the two ends and join it to both ends. The angle there is still 90°.

![A right triangle rotates around a diameter. A box touches the globe at eight corners. One byte selects three signed weights and six radii share one direction.](assets/thales-globe.gif)

In a separate Atlas experiment, we trained a tiny model to predict the next character in Shakespeare. Only the last four of its 16 input positions use **one byte per weight triple**. The first twelve use shared projections. Five bits pick a box and three bits pick a corner. In the first six-sphere layout shown above, `01001 011` selects `(16, −28, −16)`. In the [rebalanced layout](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/GUIDE.md#13-six-spheres) the same byte selects `(24, −48, −48)`. The decoder needs the matching table.

Try the input `(2, 1, −1)`. The shortest arrow `(8, −14, −8)` scores `16 − 14 + 8 = 10`. The chosen corner is twice as far along the same line, so it scores 20. Six lengths give six scores from 10 to 60.

**What worked?** With a different distribution of boxes across the six spheres, one archive restored all **110,203 bytes** of the trained integer model from **25,885 bytes**. Across eight checkpoints, the rebalanced version sampled characters **1.73× as fast** as its expanded version with the same cache. A Cartesian grid ran just as fast and predicted better.

[Explore the measurements and reproduce the model](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/thales-spheres) · [Open the longer animation](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/assets/findings/six-spheres.gif)

## What happens in Qwen3?

Two four-bit codes fit in one byte. Of the 256 possible pairs, one is zero and the rest fall on 145 distinct directions. These are directions of the raw codes. Affine offsets can change the direction of the actual weights. The [Metal experiment](metal_directions.py) reduces each pair to its smallest integer arrow plus a multiplier. For example, `(6, 8)` becomes `2 × (3, 4)`. It computes the direction scores once per input pair and looks up the results across output rows. Each group of 64 weights still needs its own scale and offset.

Doing fewer multiplications can cost more time. Building and reading tables takes memory traffic, and floating-point rounding can change a close prediction. We keep lookup optional. Try `--device cpu --kernel directions`, `--device metal --kernel metal-head` for the vocabulary projection, or `--device metal --kernel metal-all` for all eligible projections. [See the measured costs](BENCHMARKS.md#direction-lookup).

The [Atlas study of Qwen3-4B weight encoding](https://github.com/ubiubi18/thales-atlas-compiler/issues/7) asks a different question. Can a small table represent useful weights at a fixed storage budget? This runner has no 4B inference path.

## Training for your own task

**Research outlook.** We want you to be able to teach a small Qwen or DeepSeek model your own specialty using examples you choose locally. For example, a bicycle mechanic could train on repair notes and test whether the model writes clearer troubleshooting instructions for new problems.

One open question is whether training for repeated directions can make inference cheaper than ordinary fine-tuning or a small adapter. Compare freely learned directions and simple grids under the same budgets. We will measure how long learning takes and how quickly the resulting model answers, alongside its quality on the specialty and on general tasks. This release runs inference only. [See the proposed training experiments.](RESEARCH_PLAN.md#local-adaptation-and-retraining)

## Origin and license

We developed this runner from the [Thales Atlas Compiler experiments](https://github.com/ubiubi18/thales-atlas-compiler). The [MIT license](LICENSE) covers the runner and the original illustrations. Model weights and tokenizer files are downloaded separately. See the [Qwen3-0.6B-Base model card and license](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and the [MLX Community conversion](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit) for the model’s origin and terms.
