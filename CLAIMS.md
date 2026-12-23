# Claim archive

[Current scope](README.md) · [Benchmark record](BENCHMARKS.md) · [Research plan](RESEARCH_PLAN.md) · [Public review](https://github.com/ubiubi18/thales-runner/issues/1)

These entries record why we retired a conclusion or limited its scope. The original measurements remain available. A negative result applies to the implementation and workload tested.

## Retired interpretations

| Earlier interpretation | What the comparison showed |
|---|---|
| A special property of the Thales circle explains the fast GPU run. | The [direct path](metal.py) does no direction lookup. With four streams, [full lookup](BENCHMARKS.md#direction-lookup) fell from 502.40 to 50.59 tokens/s and changed two of 96 token positions. The six-word poem deliberately uses proportional weights. Its reuse follows from linearity. |
| A short replay predicts a general speed advantage. | With 24 input tokens and no prefix reuse, the [eight-token lead faded](BENCHMARKS.md#reply-length). At 128 tokens both intervals included parity. At 512 the four-stream deficit was 8.7% in one sweep and [1.93% with a wide interval in a repeat](BENCHMARKS.md#cache-growth-at-512-tokens). |
| 514 tokens/s is the rate for one user or proof of peer-to-peer scaling. | [514.15 tokens/s](BENCHMARKS.md#fp32-control) was the total for four ready streams on one M1 Max. One stream delivered 243.69. No request crossed a network. |
| A 77.2% throughput improvement means each person waited 77.2% less. | In the [heavy-load BF16 replay](BENCHMARKS.md#clean-installation-under-heavy-gpu-load) elapsed time for the fixed 96 tokens fell from 978 to 552 ms, a 43.6% reduction. Only 10 of 12 full replies matched the API. Individual arrival and waiting times were outside the test. |
| The fitted 512-direction filter left just 2.70% of the vocabulary to check on unseen text. | [371 of 384 evaluation states were also used for fitting](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7950360703). Disjoint evaluation on the same texts left **26.01%** of rows eligible. Holding out entire texts left **90.33%, 94.14% and 95.59%**. The reviewer withdrew the original estimate. |
| The CPU memory comparison demonstrates a general RAM saving. | The [single pairs](BENCHMARKS.md#cpu-reference) compared a native child process with a Python host running MLX. The process boundaries differ. |
| A smaller custom checkpoint and the fastest direct runner have shown a combined gain. | The [fast replay](BENCHMARKS.md#fp32-control) uses ordinary MLX Community Q4. The [custom Atlas conversion](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/qwen3-thales) changes the weights and vocabulary layout. Those measurements have different baselines. |

## What the speed tests actually measure

Our goal is to finish a useful answer sooner within the available memory. We checked the seven [GPU measurement files](results/) by grouping the 468 recorded times by file, kernel and stream count. Each rate is 96 divided by median elapsed seconds. We compared the recorded sequences by position and by complete eight-token reply. This is a review of the saved trials. Repeating the same workload measures timing variation on those requests.

| Question | Strongest control and result | What would decide a broader claim? |
|---|---|---|
| Did fewer waits help? | At four streams in [lighter load](results/gpu-fp32-lighter.json) FP32, changing only the waits reduced 210.3 to 186.7 ms. Under [heavy load](results/gpu-fp32-shared.json) the same change increased 529.5 to 695.9 ms. | Alternate the schedules on new requests under measured low and sustained high load. Include the delay before the first visible token. |
| Is the whole lead due to queuing? | The [general API](BENCHMARKS.md#reply-length) also does different prompt, cache and generation work. Restoring two calls explained part of the gap. A 46.2% throughput improvement means 31.6% less elapsed time on the same 96 tokens. | Vary call count, synchronization and cache policy one at a time. Match streaming and stopping behavior. |
| Does the lead extend to other engines? | At [default precision](results/gpu-lighter.json), direct vs llama.cpp gave 495.10 vs 460.26 tokens/s with four streams and 96 matching positions. With one stream only 92 matched. The llama.cpp harness repacks the weights and chooses the maximum on the CPU. | Match the sampler location and cache reservation. Compare complete answers across prompt and reply lengths, including changed tokens. |
| Are the answers better? | The [default API comparison](BENCHMARKS.md#lower-gpu-load) matched 11 of 12 complete replies with one stream and 10 of 12 with four. Even a perfect match to another runner can reproduce its mistakes. | Score both against independent reference answers and report agreement separately. |
| Does it save RAM? | [FP32, four streams](results/gpu-fp32-lighter.json) gave 711.3 vs 938.9 MiB peak MLX allocation, but 435.2 vs 433.9 MiB peak process RSS for direct vs API. They cover different memory and time intervals. | Hold cache growth and process boundaries fixed. Measure how long a context fits before memory pressure affects latency. |
| Is native CPU inference generally faster? | The [one-stream](results/runner-unregistered-cpu-one.csv) and [four-stream](results/runner-unregistered-cpu-four.csv) pairs gave 2.28× and 3.12× the MLX-LM CPU rate. A separate [3.20× result](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/reproduce/qwen3-thales/DIRECTIONS.md) used the original public file. All were short FP32 replays. | Repeat across independent starts against optimized CPU implementations with matched threads, arithmetic, input IDs and prefix state. Include cold setup. |
| Does auto mode find the fastest device? | [Device selection](thales_runner.py) tests availability and compatibility. It prefers Metal by default. Inspection can accept an unfamiliar file with a compatible layout. Neither check measures speed. | Time the same requests on both devices, freeze the choice and evaluate on unseen requests. |

## Where geometry enters the runner

A circle gives a right angle. In the [poem example](README.md#thales-logic-explained-with-a-poem), proportional weights let us reuse a sum. For example, doubling `(1, 2)` doubles the score for every input even though the length is √5. A row’s bias, the group scale and the inputs still matter.

The [optional Metal kernel](metal_directions.py) reduces the 255 nonzero four-bit pairs to 145 integer directions. It then writes a 256-entry score table **for each input pair**. For scale `s`, offset `b`, codes `u, v` and input `x, y`, the contribution is `s × (u × x + v × y) + b × (x + y)`. Only the inner sums can be shared across groups with different scales and offsets. A new input generally needs a fresh table. Even uniformly random [four-bit codes repeat](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/reproduce/qwen3-thales/DIRECTIONS.md#what-the-public-files-contain).

Keeping lookup just for the vocabulary head preserved every tested ID at four streams and reduced throughput from [502.40 to 153.16 tokens/s](results/gpu-directions-lighter.json). The loss also appeared under [heavier load](results/gpu-directions-shared.json). This is strong evidence against using these kernels by default. To credit the direction reduction itself, compare direct multiplication, a full pair table and a direction table with identical tiling, arithmetic and synchronization. Include construction time and validate output scores as well as tokens.

## Why the filter result changed

The fitted filter used Qwen3-0.6B Chat activations and a four-bit vocabulary head. In a [controlled split check](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7949365747), we held the 384 test states, calibration size of 2,048 and source mix fixed. Replacing the test states in calibration with other positions from the same texts raised the average eligible fraction from 0.89% to 31.06%. Whole-text holdouts also changed the evaluation positions. They test transfer to new material.

All those calculations used the winning score in advance. Even a small eligible fraction would still leave the cost of the filter and finding a winner. We did not measure elapsed time from those counts. The separate INT8 proposal reads every packed row and uses error bounds to decide which scores to recompute. It uses no fitted directions.

## Open questions

* **Long replies.** [Growing the cache in larger steps](BENCHMARKS.md#cache-growth-at-512-tokens) raised peak MLX allocation by 22% without a clear throughput win. Hold the 64-position step fixed and vary how frequently output is read. Check the first visible token as well as total elapsed time on new prompts.
* **Training for reuse.** Can a model learn enough repeated projections to offset grouping, lookup and memory traffic on real inputs? Compare the same task quality against unrestricted training and simple grids.
* **Vocabulary screening.** Can approximate scores plus conservative error bounds and exact rescoring improve whole-request time against a tuned direct reader? Check ties, offsets and rounding. Report every disagreement.
* **Cache keys.** In the [matched rounding comparison](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7964305807), polar and Cartesian keys each used 68 bytes per 128-dimensional key including metadata, excluding values. At 4,096 cached positions the loss difference was +0.0027 nats/token for polar, with a 95% interval of −0.0022 to +0.0077. That test showed no clear quality winner and used restored keys. A deployment comparison must include attention, values, scratch space and elapsed time.
* **Weight encoding.** [The fixed-direction Atlas test](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053) favored independent lengths on Qwen3-4B-Base. The experimental decoder expanded to 6.129 GB of model tensors. It is separate from the Qwen3-0.6B CLI here.

The [earlier overview](https://github.com/ubiubi18/thales-runner/blob/12733e1653d4d94df3fab0bc3306f9c54a059ec5/README.md) and [original hypotheses](https://github.com/ubiubi18/thales-runner/blob/12733e1653d4d94df3fab0bc3306f9c54a059ec5/RESEARCH_PLAN.md) remain available for comparison.
