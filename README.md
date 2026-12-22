# Thales Runner

A local command-line runner for **Qwen3-0.6B in MLX four-bit format** on Apple Silicon. It handles one prompt or four equal-length prompts, with **64 tokens per sequence** including the reply. The CPU and GPU read the same weights.

[Try it](#try-it) · [Compatibility](#compatibility-and-limits) · [Benchmarks](BENCHMARKS.md) · [Research plan](RESEARCH_PLAN.md) · [Claim archive](CLAIMS.md) · [Public review](https://github.com/ubiubi18/thales-runner/issues/1)

<a name="what-helped"></a>

## Results on an M1 Max

**With four streams and light GPU load, the same 12 short requests took 187 ms with the direct loop and 273 ms with the MLX-LM generator.** The unrounded medians give a 31.6% reduction in elapsed time. All 96 output tokens matched. The direct loop used ordinary arithmetic and **zero direction lookups**.

The [matched FP32 comparison](BENCHMARKS.md#fp32-control) used the same public Base Q4 checkpoint and 24 input tokens plus eight generated tokens per request. Both paths reused the same 128 prefix positions. Times include prompt processing and collecting the replies after warm-up. Loading and compilation are separate.

| Same 12 requests | One conversation at a time | Four at a time | Total throughput with four |
|---|---:|---:|---:|
| [Direct Metal loop](metal.py) | 394 ms | **187 ms** | 514.15 tokens/s |
| MLX-LM API | 492 ms | 273 ms | 351.64 tokens/s |
| Same direct loop, waiting after every step | 737 ms | 210 ms | 456.45 tokens/s |

Grouping four conversations gave us **2.11× the total throughput** of serving them one by one. The rate covers all four users together. The test did not measure the delay for a new arrival, a long chat or a network of computers.

## Results timeline

These studies entered the repository on **22 December 2026**. The latest checks come first.

| Question | Measured answer |
|---|---|
| [Does the advantage last?](BENCHMARKS.md#reply-length) | On four new prompts without prefix reuse, the lead faded by 128 output tokens. At 512 the direct loop trailed the API by 8.7%. A [repeat](BENCHMARKS.md#cache-growth-at-512-tokens) gave an uncertain 1.93% deficit. Both used a local extension. |
| [Would bigger cache steps help?](BENCHMARKS.md#cache-growth-at-512-tokens) | Growing by 256 positions instead of 64 won six of twelve pairs and raised peak MLX allocation by 22%. |
| [Did direction lookup help?](BENCHMARKS.md#direction-lookup) | In the four-stream BF16 test, direct arithmetic gave 502.40 tokens/s. Full eligible lookup gave 50.59 and changed two of 96 positions. |
| [Does the comparison depend on the other runner?](BENCHMARKS.md#lower-gpu-load) | At the default BF16 settings under lighter load, four streams gave 495.10 tokens/s versus 460.26 for llama.cpp with all 96 positions matching. Under [heavy load](BENCHMARKS.md#clean-installation-under-heavy-gpu-load) each won two rounds. |

### Default GPU settings

The default uses BF16. Compared with MLX-LM, **11 of 12 complete replies matched** with one stream and **10 of 12** with four. Use FP32 to compare identical output on the recorded prompts. Even perfect agreement leaves answer quality open. The [benchmark record](BENCHMARKS.md) separates 468 timing repetitions from the long-reply checks.

## Compatibility and limits

* **Models.** The [Base](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit), [instruction](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) and [DWQ](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit-DWQ) checkpoints passed the layout check. Only Base appears in the GPU tables. The private [Atlas conversion](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/qwen3-thales) uses a separate reader.
* **Format.** The [reader](compatibility.py) checks all 704 tensors, their layout, configuration and tokenizer checksum. It expects affine Q4, group size 64, BF16 scales and tied embeddings. `--inspect` works without a Mac.
* **Execution.** Greedy decoding on Apple Silicon. `--device auto` prefers Metal when available. It does not time the devices. The CPU path compiles in a temporary directory on each invocation. Network serving, distributed inference and general GGUF support remain outside this release.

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

The little [poem model](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/poem) gives three possible endings the same clues. If “sight” scores 10, doubling its weights gives “night” 20 and tripling them gives “light” 30. A separate phrase bonus makes “night” win after “say good.”

The circle illustrates a right angle. **Linearity** explains why the scores scale. The poem was designed to have this pattern. The fast Qwen path uses batching and scheduling.

<details>
<summary>Watch the right angle, shared sum and poem</summary>

![A phrase bonus puts night ahead at 45 after three proportional rows score 10, 20 and 30.](assets/circle-poem.gif)

<p>
  <img src="assets/05-right-angle.gif" width="32%" alt="A right triangle with sides 3, 4 and 5.">
  <img src="assets/06-one-direction.gif" width="32%" alt="Three weights point the same way.">
  <img src="assets/08-three-scores.gif" width="32%" alt="Doubling and tripling the weights turns a score of 10 into 20 and 30.">
</p>

</details>

<details>
<summary>See the sphere example and the Qwen3 lookup experiment</summary>

## The Thales globe

Spin a circle around its diameter. Its rim draws a sphere. In a separate [character model](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/thales-spheres), one byte selects three weights for the last four input positions. The first six-sphere table shown here maps `01001011` to (16, −28, −16). The [rebalanced table](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/GUIDE.md#13-six-spheres) maps it to (24, −48, −48). A Cartesian grid ran just as fast and predicted better.

![A right triangle turns around a diameter. One byte selects a corner of a box.](assets/thales-globe.gif)

## What happens in Qwen3?

The 255 nonzero pairs of four-bit codes have 145 directions. Actual weights also have scales and offsets. Computing direction scores for each new input and reading the tables cost more time than direct arithmetic here. [Calculation and controls](CLAIMS.md#where-geometry-enters-the-runner)

Optional comparisons use `--device cpu --kernel directions`, `--device metal --kernel metal-head` or `--device metal --kernel metal-all`. The [4B weight table study](https://github.com/ubiubi18/thales-atlas-compiler/issues/7) is a separate encoding experiment.

</details>

<details>
<summary>Research outlook for local training</summary>

## Training for your own task

This release runs inference only. [Local adaptation and retraining](RESEARCH_PLAN.md#local-adaptation-and-retraining) are proposals. We would compare training for shared work with ordinary fine-tuning on the same examples and evaluate both on unseen tasks.

</details>

> We used AI tools to develop and review the experiments. Check the linked trials on your workload before relying on a speed comparison.

## Origin and license

We developed this runner from the [Thales Atlas Compiler experiments](https://github.com/ubiubi18/thales-atlas-compiler). The [MIT license](LICENSE) covers the runner and the original illustrations. Model weights and tokenizer files are downloaded separately. See the [Qwen3-0.6B-Base model card and license](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and the [MLX Community conversion](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit) for the model’s origin and terms.
