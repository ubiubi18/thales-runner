# Can the same short answers come back faster?

**On eight-token replies, yes.** The direct Metal loop used the ordinary Q4 checkpoint and no direction lookup. The lead changed with reply length. Compare [lengths](#reply-length), [matched FP32 outputs](#fp32-control), [lookup](#direction-lookup) and the [CPU reference](#cpu-reference) separately.

## Published replay

We used an Apple M1 Max with 32 GiB of unified memory. Each session processes [12 fixed requests](prompts.json), four conversations with three turns each. One stream runs the conversations sequentially. Four streams process one turn from each conversation at the same time. Both modes produce **96 greedy token IDs**.

Each request starts with 24 input tokens and generates exactly eight tokens, even if a stop token appears. Each follow-up has the same 16-token prefix as the previous turn. All paths reuse those 128 positions across the session. For instance, the first two turns in one conversation ask where Emma lives and what color her dog is. The common description of Emma stays in the cache.

## Reply length

The [follow-up reported in Runner #1](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7949365747) used the same public Base Q4 checkpoint and FP32 operands on an M1 Max. Each of four new prompts had 24 input tokens. This test disabled prefix reuse. Ten process rounds rotated the order of the direct loop and MLX-LM 0.32.2. The loop retrieved IDs in groups of eight. Each method generated the requested number of tokens even after an end token. All compared output IDs matched.

| Generated tokens per request | Direct vs API, one stream | Direct vs API, four streams |
|---:|---:|---:|
| 8 | +27.7% [+26.4, +29.7] | +55.2% [+47.4, +63.0] |
| 32 | +3.8% [−1.3, +7.4] | +16.1% [+14.0, +18.4] |
| 128 | −3.3% [−7.1, +0.1] | +1.1% [−0.3, +2.4] |
| 512 | −2.4% [−3.5, −1.1] | −8.7% [−10.6, −6.6] |

Positive values mean higher throughput for the direct loop. Values are geometric means of paired speed ratios expressed as percentage changes. The 95% bootstrap intervals resample rounds. They capture timing variation on these four prompts. The last two rows required a local extension beyond the released CLI’s 64-token limit. The issue publishes the aggregate results. The seven GPU files below cover the original short replay only.

In a [separate check on the original 12 requests](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7952460122), the direct loop used eight model calls per request group and MLX-LM used ten. Splitting prompt processing and adding a look-ahead step back to the direct loop reproduced **76% of the elapsed-time gap for one stream and 37% for four**. The unexplained portion and the reversal at 512 tokens remain open. The two schedules also differ in streaming and batch handling.

### Cache growth at 512 tokens

The [reviewer raised two possibilities](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7953457672) for the slowdown. The four-prompt extension grew the key and value cache in **64-position steps** and read output every **eight tokens**. The [published short replay](metal.py) uses 32-position steps in `fixed()`. The long replay never queued 512 tokens before its first read.

In the [repeat](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7954116482) we changed the direct loop’s growth step, keeping readback fixed. We ran four 24-token prompts with 512 generated tokens per stream. We used the same public Base Q4 checkpoint, FP32 operands, MLX 0.33.0 and MLX-LM 0.32.2. Each process warmed all three paths before timing. The 12 processes covered all six orders twice. All 36 trials matched the original 2,048 output IDs.

| Path | Median elapsed time | Median peak MLX allocation |
|---|---:|---:|
| Direct, step 64 | 4.066 s | 1,283 MiB |
| Direct, step 256 | 3.926 s | 1,565 MiB |
| MLX-LM API | 3.637 s | 1,123 MiB |

Step 256 won six pairs and lost six. The separate medians above hide the pairing. Within each process we divided elapsed time for step 64 by time for step 256. The geometric mean gives a throughput change of **−0.03%** with a 95% interval of **−3.74% to +3.72%** from 20,000 bootstrap resamples of the 12 processes. The larger step raised median peak MLX allocation by 22%. We cannot infer total process memory from that counter.

Against the API, step 64 gave **−1.93%** [−8.77%, +6.59%]. The first sweep’s 8.7% deficit did not clearly repeat. GPU utilization before trials ranged from 0% to 87%. Warm-up and order differed between studies. Neither a fixed long-reply penalty nor a benefit from larger steps is established. The linked discussion reports aggregate measurements. The original seven files cover the short replay.

## Apple GPU

The seven raw files contain 468 timed sessions across lower, heavier and mixed load. We excluded warm-ups. Repeated sessions use the same prompts. The comparison measures speed, memory and output stability on this workload. It does not evaluate 468 different tasks.

### Lower GPU load

We compared the same [published runner](https://github.com/ubiubi18/thales-runner/tree/cbb1153c699f9d5cffbe9338db6af41d6a9c02fb) in a fresh Python 3.13 environment with MLX 0.33.0 and MLX-LM 0.32.2. The launcher waited for three utilization readings below 55% before each process. Observed readings were 10–48%, median 39%. The Mac was shared. We retained all passes, including a one-stream llama.cpp pass that fell to 66.6 tokens/s.

Each stream count had four rounds with a different engine order and three measured sessions in each process. The table covers [96 timed sessions](results/gpu-lighter.json). “Same IDs” compares token positions against Thales direct in the same stream group. “Same replies” compares whole eight-token completions. All 12 first predictions agreed.

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 235.17 | 408.2 | 425.1 | 557.9 | 96/96 | 12/12 |
| 1 | MLX-LM API | 188.91 | 508.2 | 425.3 | 552.7 | 94/96 | 11/12 |
| 1 | MLX synchronous | 143.44 | 669.3 | 424.7 | 557.8 | 96/96 | 12/12 |
| 1 | llama.cpp Metal | 182.10 | 527.2 | 490.6 | — | 92/96 | 11/12 |
| 4 | Thales direct | 495.10 | 193.9 | 425.6 | 634.2 | 96/96 | 12/12 |
| 4 | MLX-LM API | 349.84 | 274.4 | 425.8 | 672.5 | 90/96 | 10/12 |
| 4 | MLX synchronous | 442.03 | 217.2 | 424.5 | 634.2 | 96/96 | 12/12 |
| 4 | llama.cpp Metal | 460.26 | 208.6 | 579.2 | — | 96/96 | 12/12 |

**Speed.** Thales direct led all four rounds against each control at both stream counts. Its median throughput was 24.5% higher with one stream and 41.5% higher with four than MLX-LM’s general generator. Against llama.cpp the margins were 29.1% and 7.6%. Against an otherwise identical synchronous MLX loop they were 63.9% and 12.0%. The smaller four-stream margin against this loop shows how much the baseline matters.

| GPU path | 1 stream, min–max tokens/s | 4 streams, min–max tokens/s |
|---|---:|---:|
| Thales direct | 226.4–239.5 | 458.5–503.8 |
| MLX-LM API | 162.5–193.7 | 329.4–355.7 |
| MLX synchronous | 117.1–155.4 | 413.0–452.4 |
| llama.cpp Metal | 66.6–215.2 | 433.3–471.4 |

**Memory.** Peak process memory was within 1 MiB of the MLX-LM generator. Compared with llama.cpp, Thales used 13.4% less peak RSS with one stream and 26.5% less with four. With four streams MLX allocator peaks were 634.2 MiB for Thales and 672.5 MiB for the generator, a 5.7% difference. With one stream Thales allocated 0.9% more. Runtime, cache and file layouts differ.

**Agreement.** The output comparisons were unchanged across lighter and heavier GPU load. With four streams Thales matched every token the llama.cpp control generated. With one stream four positions in one reply differed. The [FP32 check](#fp32-control) compares all MLX paths with the native CPU.

### Clean installation under heavy GPU load

We used the same clean installation. The GPU was already at **98–99% utilization** before each process launched. This is a measurement of a shared Mac. A dedicated GPU can give substantially different numbers.

We repeated the same four-round design for [96 timed sessions](results/gpu-clean.json).

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 70.59 | 1360.0 | 425.2 | 557.9 | 96/96 | 12/12 |
| 1 | MLX-LM API | 52.62 | 1824.5 | 425.8 | 552.7 | 94/96 | 11/12 |
| 1 | MLX synchronous | 51.87 | 1850.8 | 425.2 | 557.8 | 96/96 | 12/12 |
| 1 | llama.cpp Metal | 52.05 | 1844.4 | 490.4 | — | 92/96 | 11/12 |
| 4 | Thales direct | 173.96 | 551.8 | 426.0 | 634.2 | 96/96 | 12/12 |
| 4 | MLX-LM API | 98.16 | 978.0 | 425.5 | 672.5 | 90/96 | 10/12 |
| 4 | MLX synchronous | 117.04 | 820.2 | 425.1 | 634.2 | 96/96 | 12/12 |
| 4 | llama.cpp Metal | 146.81 | 653.9 | 576.9 | — | 96/96 | 12/12 |

**Speed under heavy load.** The four-stream replay took 552 ms with the direct loop and 978 ms with the general MLX-LM API. That is 43.6% less elapsed time for 96 tokens, or 77.2% higher aggregate throughput. With one stream the throughput gain was 34.2%. The direct loop won all four rounds against the API at each stream count. Eleven of 12 replies matched with one stream and ten with four.

Against llama.cpp the pooled throughput margins were 35.6% with one stream and 18.5% with four. The direct loop won all four one-stream rounds. **The four-stream comparison split two rounds each.** Those pooled medians do not establish a repeatable four-stream advantage.

| GPU path | 1 stream, min–max tokens/s | 4 streams, min–max tokens/s |
|---|---:|---:|
| Thales direct | 58.2–74.8 | 154.1–219.4 |
| MLX-LM API | 47.6–60.6 | 89.5–114.1 |
| MLX synchronous | 41.8–62.6 | 107.7–123.4 |
| llama.cpp Metal | 50.3–68.9 | 125.1–192.3 |

**Memory.** Thales and the MLX-LM generator were within 1 MiB of each other in peak RSS. Thales used 13.3% less process RSS with one stream and 26.2% less with four than this llama.cpp configuration. Cache allocation differs across engines. A change of Python environment alone shifted RSS by about 142 MiB in the [initial measurements](#initial-shared-gpu-measurements).

**Agreement.** Against the native CPU reference, Thales matched 92/96 token positions with one stream and 96/96 with four. llama.cpp matched 96/96 with both. The MLX-LM API matched 90/96 with both. The [FP32 control](#fp32-control) recovered all 96 for each MLX path.

### How to read the comparison

- **Thales direct** runs Qwen3 through MLX-LM. Its fixed-length schedule projects just the last hidden state into vocabulary scores and queues the eight dependent steps. Python retrieves the output after the block.
- **MLX-LM API** uses the library’s `generate_step` for one stream and `BatchGenerator` for four. It uses its own default cache allocation and generation behavior. The workload and prefix reuse are held constant.
- **MLX synchronous** runs the same short loop as Thales direct with an explicit wait after every token. This isolates the effect of queueing. It is a control built with MLX, separate from the public generator.
- **llama.cpp Metal** runs a pinned unmodified library through [a C++ token-ID harness](benchmarks/llama_metal.cpp). All 29 layers must be offloaded. It uses the library’s cache layout with 256 reserved positions per stream and selects the largest logit on the host. This setup measures that particular application of llama.cpp. Other cache sizes, samplers and versions may behave differently.

The first three paths use BF16 scales by default and read the same 335,450,548-byte [MLX Community Qwen3-0.6B-Base-4bit file](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7), SHA-256 `df1aeafa086693e0db298ae84a3dac272c021f82d2a446772e0d8e05b00bcaae`.

The llama.cpp control uses a **different representation** of the same weights. The [local repacker](benchmarks/repack.py) copies the original four-bit codes into Q4_1 blocks. It repeats each scale and bias for two blocks of 32 and requires exact BF16 to FP16 conversion. Normalization weights are widened to FP32. We read the 372,771,360-byte GGUF back through the independent GGUF decoder and compared **all 596,049,920 reconstructed parameter values** to the source in FP32. Every value matched. Inference kernels, rounding and cache formats can still differ. The temporary GGUF is only for token-ID replay and contains no tokenizer.

### Measurement rules

- Each engine gets a fresh process for each round and stream count. The launcher rotates the engine order and alternates which stream count goes first. Each process records three GPU utilization samples before launch. The shared runs used a ceiling of 100%, allowing 99% load. Background load can change while it runs.
- The timer includes prefix handling, remaining prompt evaluation, eight greedy steps, GPU synchronization and retrieval of all IDs. It excludes Python startup, validation, model loading, compilation, one warm-up session, and GGUF conversion. Tokens/s is **96 divided by median elapsed seconds**, aggregated across the requests. Four-stream throughput does not measure one user’s response latency.
- Memory figures are the median of the process peaks across rounds. RSS includes runtime overhead and setup. MLX peaks count allocator-tracked bytes after warm-up. macOS can account for shared and mapped pages differently across engines. Neither counter alone measures all physical GPU memory. The two counters must never be added.
- We require stable token IDs across repetitions within a path. A match counts equal positions against Thales direct in the same precision and stream count. A different first choice can change everything that comes after it. This is a reproducibility check. To measure answer quality we would need a separate evaluation with correct answers.

### FP32 control

We kept the four-bit codes packed and widened the BF16 scales, biases and normalization tensors to FP32. Every path matched all 96 native CPU token IDs in both stream modes. Each path generated exactly the same 12 eight-token replies throughout the tests. llama.cpp uses different internal arithmetic and is outside this FP32 comparison.

#### Lower load

Before the [54 timed sessions](results/gpu-fp32-lighter.json) the GPU readings ranged from 10% to 28%. We rotated the three paths through three rounds with three timed passes per process.

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 243.69 | 393.9 | 435.2 | 616.8 | 96/96 | 12/12 |
| 1 | MLX-LM API | 195.06 | 492.2 | 433.2 | 634.4 | 96/96 | 12/12 |
| 1 | MLX synchronous | 130.31 | 736.7 | 434.1 | 616.8 | 96/96 | 12/12 |
| 4 | Thales direct | 514.15 | 186.7 | 435.2 | 711.3 | 96/96 | 12/12 |
| 4 | MLX-LM API | 351.64 | 273.0 | 433.9 | 938.9 | 96/96 | 12/12 |
| 4 | MLX synchronous | 456.45 | 210.3 | 434.5 | 711.3 | 96/96 | 12/12 |

Thales delivered **24.9% more throughput for one stream and 46.2% more for four** than the standard MLX-LM generator. It beat the synchronous MLX control by 87.0% and 12.6% respectively. All three rounds favored Thales at each stream count. Its process RSS exceeded the generator’s by 2.0 MiB and 1.3 MiB. Four-stream MLX allocator peaks were 711.3 versus 938.9 MiB, a 24.2% reduction.

The comparison within this table holds arithmetic precision and output IDs constant. The BF16 and FP32 sessions took place at different times with different background load. Their absolute timings do not establish which precision is usually faster.

#### Heavy load

The GPU was already at 98–99% utilization before these sessions. Across [54 timed sessions](results/gpu-fp32-shared.json), every path matched the native CPU reference on **all 96 tokens**.

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 68.14 | 1408.9 | 434.8 | 616.8 | 96/96 | 12/12 |
| 1 | MLX-LM API | 54.72 | 1754.3 | 433.3 | 634.4 | 96/96 | 12/12 |
| 1 | MLX synchronous | 42.43 | 2262.6 | 434.3 | 616.8 | 96/96 | 12/12 |
| 4 | Thales direct | 137.95 | 695.9 | 435.0 | 711.3 | 96/96 | 12/12 |
| 4 | MLX-LM API | 93.37 | 1028.2 | 433.8 | 938.9 | 96/96 | 12/12 |
| 4 | MLX synchronous | 181.30 | 529.5 | 434.2 | 711.3 | 96/96 | 12/12 |

Thales delivered 24.5% and 47.8% higher throughput than the general MLX-LM API with one and four streams. Four-stream MLX allocations fell 24.2%. Process RSS was about 1 MiB higher. The synchronous control won the four-stream FP32 comparison, showing that queueing is workload-dependent.

### Direction lookup

#### Lower load

We compared the same default BF16 path with both direction kernels. In these [36 timed sessions](results/gpu-directions-lighter.json), GPU readings before launch ranged from 10% to 25%. The fixed workload and cache settings stayed unchanged.

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 235.34 | 407.9 | 425.6 | 557.9 | 96/96 | 12/12 |
| 1 | Thales head lookup | 116.38 | 824.9 | 425.8 | 557.9 | 96/96 | 12/12 |
| 1 | Thales all lookup | 45.46 | 2111.7 | 426.4 | 557.8 | 93/96 | 10/12 |
| 4 | Thales direct | 502.40 | 191.1 | 426.0 | 634.2 | 96/96 | 12/12 |
| 4 | Thales head lookup | 153.16 | 626.8 | 426.2 | 634.2 | 96/96 | 12/12 |
| 4 | Thales all lookup | 50.59 | 1897.7 | 426.9 | 790.4 | 94/96 | 11/12 |

The lookup kernels build and read extra tables. In the four-stream test the head-only path delivered 69.5% fewer tokens/s and broader lookup delivered 89.9% fewer than direct arithmetic. We retained a slow one-stream direct pass of about 70 tokens/s when GPU conditions changed during a round. The head-only variant kept the same token IDs. Extending lookup to internal projections changed three positions with one stream and two with four. The size of the penalty depends on the kernel and the model.

#### Heavy load

In [36 timed sessions](results/gpu-directions-shared.json) under heavy GPU load, both lookups were slower than direct multiplication. Looking up just the vocabulary projection preserved all 96 outputs. Looking up every eligible projection changed three positions with one stream and two with four. This is why the runner defaults to direct arithmetic.

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 66.65 | 1440.4 | 425.6 | 557.9 | 96/96 | 12/12 |
| 1 | Thales head lookup | 45.70 | 2100.5 | 426.2 | 557.9 | 96/96 | 12/12 |
| 1 | Thales all lookup | 18.07 | 5312.9 | 427.0 | 557.8 | 93/96 | 10/12 |
| 4 | Thales direct | 142.22 | 675.0 | 426.1 | 634.2 | 96/96 | 12/12 |
| 4 | Thales head lookup | 65.53 | 1464.9 | 426.4 | 634.2 | 96/96 | 12/12 |
| 4 | Thales all lookup | 23.11 | 4154.2 | 426.1 | 790.4 | 94/96 | 11/12 |

`metal-head` replaces the large final vocabulary projection with a direction table. `metal-all` also replaces compatible internal projections. Both retain ordinary MLX multiplication for larger prefill batches. See the [geometry and kernels](metal_directions.py).

### Initial shared GPU measurements

The GPU was shared with another workload. This first comparison used an existing research environment with PyTorch 2.8.0 installed. Importing the MLX model stack also loaded PyTorch in this environment. A separate import check measured about 230 MiB before loading the model, versus 89 MiB in a fresh installation. **Use process memory figures only within the same setup.** The FP32 and direction tests used the fresh environment. We measured four rounds per stream count, three timed sessions per engine in each round. The MLX paths use BF16 scales and activations. llama.cpp uses the same numerical weight values with its own arithmetic. **Treat these as shared-machine measurements.** [Raw 96 sessions, including every token ID and GPU load sample](results/gpu-shared.json).

| Streams | GPU path | Tokens/s | Median ms | Peak RSS MiB | MLX peak MiB | Same IDs | Same replies |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Thales direct | 69.76 | 1376.1 | 567.2 | 557.9 | 96/96 | 12/12 |
| 1 | MLX-LM API | 56.06 | 1712.6 | 567.5 | 552.7 | 94/96 | 11/12 |
| 1 | MLX synchronous | 61.75 | 1554.6 | 566.2 | 557.8 | 96/96 | 12/12 |
| 1 | llama.cpp Metal | 59.91 | 1602.3 | 491.0 | — | 92/96 | 11/12 |
| 4 | Thales direct | 283.13 | 339.1 | 567.4 | 634.2 | 96/96 | 12/12 |
| 4 | MLX-LM API | 171.97 | 558.2 | 567.1 | 672.5 | 90/96 | 10/12 |
| 4 | MLX synchronous | 185.50 | 517.5 | 567.0 | 634.2 | 96/96 | 12/12 |
| 4 | llama.cpp Metal | 256.21 | 374.7 | 577.7 | — | 96/96 | 12/12 |

Each path produced the same token IDs as its counterpart in the clean-install run.

### How much did load matter?

The table below gives aggregate tokens per second for each round. The load column spans the four median pre-launch GPU readings for that round. Each process contributes the median of three timed passes. Load can change after launch. In particular, the second one-stream round crossed a change in background activity.

| Streams | Round | GPU before | Thales | MLX-LM API | llama.cpp | MLX synchronous |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 43–54% | 226.41 | 187.91 | 170.38 | 147.85 |
| 1 | 2 | 42–99% | 68.41 | 56.14 | 52.31 | 65.44 |
| 1 | 3 | 99% | 66.13 | 50.55 | 67.80 | 60.05 |
| 1 | 4 | 99% | 69.34 | 55.21 | 52.03 | 43.74 |
| 4 | 1 | 42–46% | 494.35 | 330.58 | 458.95 | 442.03 |
| 4 | 2 | 43–45% | 493.69 | 351.94 | 452.94 | 443.56 |
| 4 | 3 | 98–99% | 177.33 | 105.79 | 181.75 | 110.78 |
| 4 | 4 | 99% | 167.09 | 100.55 | 129.30 | 113.54 |

Thales beat MLX-LM’s general generator in all eight round comparisons. It beat llama.cpp in six and lost twice by about 2.5%. The speed of the same four-stream Thales path ranged from 167 to 494 tokens/s across rounds. Pooling light and heavy loads can give a median that resembles neither. Prefer comparisons within each round.

## CPU reference

These are the original, separate paired measurements from the [Thales research project](https://github.com/ubiubi18/thales-atlas-compiler). The checkpoint had one extra metadata field to test recognition of an unfamiliar file. Its tensor payload matched the public Base checkpoint byte for byte. The SHA-256 of both tensor payloads was `ecc2163a955807c7ff7ce513568066c27ad87e1bb3b626ccddf9ec131130655c`. The complete file hash changed to `f9144e3e89bae25f2281325383f60a0a935cd658f739b841efdfc1bbe11bdb77`. Both paths widened BF16 scales and norms to FP32.

| Streams | Thales native CPU | MLX-LM CPU control | Peak RSS, native / MLX | Token matches |
|---|---:|---:|---:|---:|
| [1](results/runner-unregistered-cpu-one.csv) | 8.88 s | 20.26 s | 330 / 618 MiB | 96/96 |
| [4](results/runner-unregistered-cpu-four.csv) | 6.39 s | 19.93 s | 352 / 654 MiB | 96/96 |

One pair per configuration on a shared machine. The native figure covers the C++ child process. The MLX figure includes its Python host. These single pairs are historical reference points, separate from the repeated GPU trials. The ratios do not establish an advantage over optimized CPU inference in general.

## Reproduce

Start with the [installation and model download](README.md#try-it). Within the activated virtual environment, you can rerun the MLX paths directly. The commands below use the lower-load threshold of 55. For the heavy-load measurements the threshold was 100. For a quieter GPU use 25. The threshold cannot reproduce a background workload. Use a fresh output filename for each command.

```sh
model=models/base/model.safetensors
THALES_BASE_MODEL="$model" python -m unittest -v test_runner
nice -n 10 python -m benchmarks.gpu "$model" --rounds 3 --runs 3 --idle-below 55 --out mlx-local.json
nice -n 10 python -m benchmarks.gpu "$model" --suite fp32 --rounds 3 --runs 3 --idle-below 55 --out fp32-local.json
nice -n 10 python -m benchmarks.gpu "$model" --suite directions --rounds 3 --runs 2 --idle-below 55 --out directions-local.json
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
nice -n 10 python -m benchmarks.gpu models/base/model.safetensors --llama "$llama" \
  --rounds 4 --runs 3 --idle-below 55 --out gpu-local.json
```

`--idle-below` polls the macOS GPU counter. Omit it on systems without the counter. After 30 minutes without a quiet window the launcher exits and leaves any completed sessions in the output file. Only a completed run has a `summary` section.
