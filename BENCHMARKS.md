# Can the same short answers come back faster?

We used an Apple M1 Max with 32 GiB of unified memory. Each session processes [12 fixed requests](prompts.json), four conversations with three turns each. One stream runs the conversations sequentially. Four streams process one turn from each conversation at the same time. Both modes produce **96 greedy token IDs**.

Each request starts with 24 input tokens and generates exactly eight tokens, even if a stop token appears. Each follow-up has the same 16-token prefix as the previous turn. All paths reuse those 128 positions across the session. For instance, the first two turns in one conversation ask where Emma lives and what color her dog is. The common description of Emma stays in the cache.

## Apple GPU

Run the [benchmark commands](#reproduce) to compare the four execution paths on your Mac. Each session records time, memory and all 96 generated IDs.

### How to read the comparison

- **Thales direct** runs Qwen3 through MLX-LM. Its fixed-length schedule projects just the last hidden state into vocabulary scores and queues the eight dependent steps. Python retrieves the output after the block.
- **MLX-LM API** uses the library’s `generate_step` for one stream and `BatchGenerator` for four. It uses its own default cache allocation and generation behavior. The workload and prefix reuse are held constant.
- **MLX synchronous** runs the same short loop as Thales direct with an explicit wait after every token. This isolates the effect of queueing. It is a control built with MLX, separate from the public generator.
- **llama.cpp Metal** runs a pinned unmodified library through [a C++ token-ID harness](benchmarks/llama_metal.cpp). All 29 layers must be offloaded. It uses the library’s cache layout with 256 reserved positions per stream and selects the largest logit on the host. This setup measures that particular application of llama.cpp. Other cache sizes, samplers and versions may behave differently.

The first three paths read the same 335,450,548-byte [MLX Community Qwen3-0.6B-Base-4bit file](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7), SHA-256 `df1aeafa086693e0db298ae84a3dac272c021f82d2a446772e0d8e05b00bcaae`.

The llama.cpp control uses a **different representation** of the same weights. The [local repacker](benchmarks/repack.py) copies the original four-bit codes into Q4_1 blocks. It repeats each scale and bias for two blocks of 32 and requires exact BF16 to FP16 conversion. Normalization weights are widened to FP32. We read the 372,771,360-byte GGUF back through the independent GGUF decoder and compared **all 596,049,920 reconstructed parameter values** to the source in FP32. Every value matched. Inference kernels, rounding and cache formats can still differ. The temporary GGUF is only for token-ID replay and contains no tokenizer.

### Measurement rules

- Each engine gets a fresh process for each round and stream count. The launcher rotates the engine order and alternates which stream count goes first. We wait for three GPU utilization readings below 25% before starting each process. Background load can still change while it runs.
- The timer includes prefix handling, remaining prompt evaluation, eight greedy steps, GPU synchronization and retrieval of all IDs. It excludes Python startup, validation, model loading, compilation, one warm-up session, and GGUF conversion. Tokens/s is **96 divided by median elapsed seconds**, aggregated across the requests. Four-stream throughput does not measure one user’s response latency.
- Memory figures are the median of the process peaks across rounds. RSS includes runtime overhead and setup. MLX peaks count allocator-tracked bytes after warm-up. macOS can account for shared and mapped pages differently across engines. Neither counter alone measures all physical GPU memory. The two counters must never be added.
- We require stable token IDs across repetitions within a path. A match counts equal positions against Thales direct in the same precision and stream count. A different first choice can change everything that comes after it. This is a reproducibility check. To measure answer quality we would need a separate evaluation with correct answers.

### FP32 control

The FP32 suite keeps the packed four-bit codes and widens BF16 tensors to FP32 before generation. Compare the output IDs with the CPU reference to check whether a different precision changes a close prediction.

### Direction lookup

The direction suite compares two scope choices with direct MLX multiplication on identical requests.

`metal-head` replaces the large final vocabulary projection with a direction table. `metal-all` also replaces compatible internal projections. Both retain ordinary MLX multiplication for larger prefill batches. See the [geometry and kernels](metal_directions.py).

## CPU reference

These are the original, separate paired measurements from the [Thales research project](https://github.com/ubiubi18/thales-atlas-compiler). The checkpoint had one extra metadata field to test recognition of an unfamiliar file. Its tensor payload matched the public Base checkpoint byte for byte. The complete file hash changed to `f9144e3e89bae25f2281325383f60a0a935cd658f739b841efdfc1bbe11bdb77`. Both paths widened BF16 scales and norms to FP32.

| Streams | Thales native CPU | MLX-LM CPU control | Peak RSS, native / MLX | Token matches |
|---|---:|---:|---:|---:|
| [1](results/runner-unregistered-cpu-one.csv) | 8.88 s | 20.26 s | 330 / 618 MiB | 96/96 |
| [4](results/runner-unregistered-cpu-four.csv) | 6.39 s | 19.93 s | 352 / 654 MiB | 96/96 |

One pair per configuration on a shared machine. The native figure covers the C++ child process. The MLX figure includes its Python host. These single pairs are historical reference points, separate from the repeated GPU trials. The ratios do not establish an advantage over optimized CPU inference in general.

## Reproduce

Start with the [installation and model download](README.md#try-it). Within the activated virtual environment, you can rerun the MLX paths directly. Use a fresh output filename for each command.

```sh
model=models/base/model.safetensors
THALES_BASE_MODEL="$model" python -m unittest -v test_runner
python -m benchmarks.gpu "$model" --rounds 3 --runs 3 --idle-below 25 --out mlx-local.json
python -m benchmarks.gpu "$model" --suite fp32 --rounds 3 --runs 3 --idle-below 25 --out fp32-local.json
python -m benchmarks.gpu "$model" --suite directions --rounds 3 --runs 2 --idle-below 25 --out directions-local.json
```

For the additional llama.cpp control, install CMake and build [the tested revision](https://github.com/ggml-org/llama.cpp/commit/ef5421c58de4dc8a16d43b920701f5e83589621c). The benchmark uses its own temporary directory for the converted file and helper executable.

```sh
mkdir -p build
git clone https://github.com/ggml-org/llama.cpp.git build/llama.cpp
llama="$PWD/build/llama.cpp"
git -C "$llama" checkout --detach ef5421c58de4dc8a16d43b920701f5e83589621c
python -m pip install numpy pyyaml tqdm requests
cmake -S "$llama" -B "$llama/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF
cmake --build "$llama/build" --target llama -j 3
python -m benchmarks.gpu models/base/model.safetensors --llama "$llama" \
  --rounds 4 --runs 3 --idle-below 25 --out gpu-local.json
```

`--idle-below` polls the macOS GPU counter. Omit it on systems without the counter. After 30 minutes without a quiet window the launcher exits and leaves any completed sessions in the output file. Only a completed run has a `summary` section.
