# Thales Runner research plan

**Qwen and DeepSeek · CPU and GPU**

[Current release](README.md) · [Measured limits](BENCHMARKS.md#reply-length) · [Retired claims](CLAIMS.md) · [Runner review](https://github.com/ubiubi18/thales-runner/issues/1) · [Atlas encoding study](https://github.com/ubiubi18/thales-atlas-compiler/issues/7)

**Current priorities.** Find why the short-reply advantage disappears as replies grow. Measure batching and prefix reuse separately from arithmetic. For models trained to share work, compare unconstrained alternatives with circle and sphere designs. Choose the fastest verified implementation for the workload, even if it uses no geometry.

How much work can we avoid while generating the same answer? We want ordinary computers to run stronger open models. We will start with small checkpoints, measure complete requests and make every useful result independently reproducible. Each verified improvement sets the starting point for the next round.

## 1. What we are building

Work in [Thales Runner](https://github.com/ubiubi18/thales-runner). Start by checking the current revision, local changes, instructions and benchmark evidence. Build a runner that inspects a checkpoint and the available hardware, tests compatible execution strategies and chooses the best verified one for the workload. Give users a choice between response time, throughput, memory use and energy. Keep an explicit device override and a reliable direct path.

Our long-term scope includes **all Qwen and DeepSeek families**. Track dense models, mixtures of experts, base models, chat, reasoning, code, distillations, fine-tunes, multimodal models, embeddings and rerankers. Record evidence separately for each architecture, checkpoint, precision, task and device.

Start with unchanged public weights. Measure optional preparation, compression, modified weights and retraining separately. Keep public reproduction steps separate from archived results requiring access to the [custom Qwen3 checkpoint](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/qwen3-thales). The Thales Q4 checkpoint is private on Hugging Face while research continues.

## 2. What we already know

At [revision bff2c0e](https://github.com/ubiubi18/thales-runner/tree/bff2c0ea57c862b1db33db95cea526863707abfe), the runner supports compatible MLX affine Q4 Qwen3-0.6B checkpoints on Apple Silicon. It handles greedy generation with one stream or four equal-length streams and a 64-token limit per sequence. Automatic selection currently prefers Metal when available.

The [reference replay](https://github.com/ubiubi18/thales-runner/blob/bff2c0ea57c862b1db33db95cea526863707abfe/BENCHMARKS.md) uses 12 requests, each with 24 input tokens and eight generated tokens. It reuses 128 prefix positions. The following M1 Max results include prompt processing. Four-stream rates are totals.

| Historical comparison | One stream | Four streams |
|---|---:|---:|
| Native CPU vs MLX-LM CPU, FP32 control | 8.88 vs 20.26 s | 6.39 vs 19.93 s |
| Metal direct vs MLX-LM, FP32 control | 243.69 vs 195.06 tokens/s | 514.15 vs 351.64 tokens/s |
| Metal direct vs llama.cpp Metal, default comparison | 235.17 vs 182.10 tokens/s | 495.10 vs 460.26 tokens/s |

The CPU figures come from one pair per setting on a file with the same tensor data and changed metadata. The CPU memory measurements also covered different process boundaries. In the FP32 control the four-bit codes stayed unchanged. All three MLX paths matched all 96 native CPU output IDs. At default precision some outputs differed. Background load changed performance substantially. Token agreement alone says nothing about answer quality.

In a [separate four-stream Metal experiment](https://github.com/ubiubi18/thales-runner/blob/bff2c0ea57c862b1db33db95cea526863707abfe/BENCHMARKS.md#direction-lookup), direct arithmetic reached **502.40 tokens/s**, vocabulary lookup reached **153.16** and lookup throughout reached **50.59**. The last path changed two token positions. Every new shortcut must pay for its own indexing, memory traffic and synchronization.

## 3. Five hypotheses

These were the original research questions. They describe proposed mechanisms. The [claim archive](CLAIMS.md) records failed explanations and what a stronger test needs to show.

* **A–C remain exploratory.** Proportional weights can share a sum for a fixed input. A right triangle alone gives no speed guarantee. Quantized codes that look proportional may represent different directions after affine offsets.
* **D needs a new baseline.** The [fitted 512-direction screen](CLAIMS.md#why-the-filter-result-changed) left 90–96% of rows eligible on whole-text holdouts even with a known winning score. Test any alternative against a tuned direct reader.
* **E needs evidence on real outputs.** Prefer a simple delay when it predicts as well. A successful test on an artificial tone establishes that the predictor can follow that tone.

Thales’ theorem gives us a right angle. Pythagoras relates the side lengths. Linearity lets us share sums. A geometric relationship can give us an exact result, a safe bound or a promising candidate. We will label which one we have. A candidate may change what we check first. Skipping work requires a valid guarantee under the selected arithmetic.

### A. Do whole-number right triangles earn a special shortcut?

For input `(2,1)`, weights `(3,4)` score 10 and `(6,8)` score 20. Their lengths are 5 and 10. We can also double the score of `(1,2)` to get the score of `(2,4)`, even though the first length is √5.

**Hypothesis.** Whole-number lengths may make normalization, storage or comparisons cheaper. Proportional weights already share work through linearity. We need to measure the extra value of the integer length.

Compare integer-length directions, equally frequent directions with non-integer lengths and ordinary packed arithmetic. Match reuse counts, data width and input columns. Include random Q4 controls. Count matches before and after each group’s scale and offset. If both direction sets perform alike, credit proportionality.

### B. Can a Thales globe turn eight corners into a few shared sums?

A 3-by-4 rectangle has a diagonal of 5. Give it a depth of 12 and the box has a diagonal of 13. Its eight corners sit on a sphere with that diagonal as a diameter. From any other corner, the lines to the two ends of the diameter meet at 90°.

Put one corner at the origin. For input `(2,1,1)`, the far corner `(3,4,12)` scores 22. Opposite corners add to that same vector.

| First corner | Score | Opposite corner | Score by subtraction | Triangle sides |
|---|---:|---|---:|---|
| (3,4,0) | 10 | (0,0,12) | 22 − 10 = 12 | 5, 12, 13 |
| (3,0,0) | 6 | (0,4,12) | 22 − 6 = 16 | 3, √160, 13 |

**Hypothesis.** A small group of nearby weight rows may contain enough opposite corners, reflections and repeated directions to reuse partial sums in registers. Opposite corners explain the subtraction. Both rows work, so we can isolate any extra benefit of whole-number side lengths.

Count naturally occurring groups in unchanged weights, within the same input columns and small blocks that can be processed together. Compare one, two, three and six concentric spheres, including 2× and 3× radii where representable. Compare with plain complementary pairs, Cartesian grids and direct arithmetic at equal storage cost. Test designed codebooks separately. An ordinary Cartesian grid was just as fast in the [earlier six-sphere experiment](https://github.com/ubiubi18/thales-atlas-compiler/blob/61009286033f71aa13659aa3b1b66e06a441269b/reproduce/thales-spheres/README.md).

### C. Can a right angle preserve an answer when the input changes?

A weight `(3,4)` scores 10 on input `(2,1)`. The input changes by `(4,−3)`. The change in score is `3×4 + 4×(−3) = 0`. The new input `(6,−2)` still scores 10. Every multiple of that weight also keeps its previous score.

**Hypothesis.** If one cheap check proves that an input change is perpendicular to a direction shared by many rows, we can reuse the corresponding contributions across tokens.

Measure exact cancellations in pairs, triples and larger blocks. Include the cost of retaining state and detecting the change. A full dot product just to discover zero defeats the purpose. Apply the test to the actual input of each linear operation. Recheck after normalization and nonlinear operations. Keep near-cancellation and joint rounding in a separate quality experiment.

### D. Can one sphere rule out thousands of next tokens?

Group vocabulary weight rows inside a ball with center `c` and radius `r`. For input `x`, every row in that ball scores at most `x·c + ‖x‖r` before bias. If the center scores 10, the input length is 5 and the radius is 1, the best possible score is 15. A verified score of 16 lets us skip the entire group.

**Hypothesis.** Finding a strong candidate early can eliminate enough weight reads to speed up greedy decoding.

Use a known winning score only to measure the best possible pruning for a fixed bound. For any runtime claim, find the threshold during execution, measure all required reads and include indexing, bound evaluation and rescoring. Separate a fitted projection filter, balls around vocabulary rows and an INT8 pass that reads every row. Calibration, validation and final testing must use separate documents.

Use conservative bounds for rounding, biases and score adjustments. Evaluate ties and uncertain cases directly. Restrict this experiment to greedy selection. Sampling and full probability outputs require their own correctness argument.

### E. Can resonance tell us where to look first?

If an expert is selected at positions 2, 6 and 10, we can predict another visit at 14. We can start fetching it early. The model’s router still decides which experts run.

**Hypothesis.** Recurring patterns can predict useful vocabulary groups or expert reads early enough to hide memory delays. Combine this prediction with D for vocabulary scoring. If we predict the group containing the token scoring 16, check it first. Only the verified 16 lets us discard groups whose upper bounds are strictly lower. A wrong prediction costs time but leaves the answer intact.

Compare fixed delays, recent use, frequency, position alone, evenly spaced angles and Thales angles. Shuffle time order and remove position trends. Fit on calibration data and freeze the predictor before testing. The [earlier resonance study](https://github.com/ubiubi18/thales-atlas-compiler/blob/61009286033f71aa13659aa3b1b66e06a441269b/reproduce/arm-atlas/RESONANCE.md) found that simple delays saved more traffic on real outputs.

Test D alone, E alone, both together and neither. Count wasted reads, cache evictions, latency and total throughput. Reject a more complicated predictor if a simple one performs as well.

## 4. CPU and GPU research

Profile weight movement, arithmetic, attention, vocabulary scoring, allocation and synchronization separately. Start with the fastest direct implementation. Test a hypothesis separately when it has a plausible path to a measurable saving. Measure small kernels and complete requests. A CPU win can become a GPU loss.

| Track | Experiments | Main comparison |
|---|---|---|
| CPU | ARM NEON and x86 vector operations on packed weights, cache-sized blocks, shared unpacking across users, thread scaling, prefetching and persistent loading | Current native runner, MLX-LM CPU and optimized llama.cpp CPU at matched thread counts where supported |
| Apple GPU | Fused projections, direct packed arithmetic, register and buffer reuse, attention kernels, fewer launches and device-side decisions without a CPU round trip per token | Current Metal runner, MLX-LM, synchronous MLX and llama.cpp Metal |
| Other GPUs | Evaluate NVIDIA CUDA, AMD ROCm and portable backends as hardware becomes available | Strong native engine on the same device, weights and workload |
| CPU and GPU together | Split prompt processing and generation, overlap transfers with computation, test expert placement | Fastest verified single-device path including all transfer and cache costs |
| Memory and storage | Compare resident data, memory mapping, compressed tables, selective SSD reads and expert prefetching | Cold and warm runs with page faults, bytes read, working memory and tail latency |

Build measured device selection. Eliminate incompatible paths, calibrate the viable options and save a local profile keyed by model, device, software, precision and workload shape. Include calibration time, switching costs and the number of requests needed to break even. Keep private request content out of profiles.

## 5. Model and workload coverage

Start with the small Qwen and DeepSeek representatives. The remaining items describe what we want to cover. Measurements and technical dependencies determine their order.

1. Reproduce the [pinned public Qwen3-0.6B Base Q4](https://huggingface.co/mlx-community/Qwen3-0.6B-Base-4bit/tree/f493c65c2f0ff5a5fe37cc435cf8e2f1b6e72cf7) replay on CPU and GPU. Add a chat checkpoint and an independent fine-tune.
2. Establish [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/main/config.json) early. Its Qwen2 architecture tests dense inference. Use [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/config.json) as a candidate for native DeepSeek attention and expert routing.
3. Scale through Qwen3-1.7B, 4B and 8B where practical. Extend to larger Qwen and DeepSeek variants. Track identified, structurally compatible, loaded, output-verified and benchmarked checkpoints separately.
4. For large checkpoints on memory-limited ARM systems such as Raspberry Pi, verify provenance, configuration, shard completeness, tensor layout and precision. Keep the weights read-only and sample early, middle and late layers deterministically within a memory and I/O budget. Separate projection, expert, layer and full-model results. Separate simulated traces from measured routing on public inputs.
5. Extend context beyond the current 64-token limit. Choose each next length from actual use cases, memory headroom and the last verified boundary. Add streaming, uneven batches, cancellation, arrivals during generation and isolated prefix caches. Test speculative decoding with target verification. Evaluate local multi-worker and peer-to-peer designs only after single-device results are dependable.

### Local adaptation and retraining

Explore an optional training mode for people with a particular subject, language or writing task. A bicycle mechanic, for example, could supply repair notes, examples of useful answers and a separate set of unseen faults. The runner should help them decide whether training is worth the effort. The current release supports inference only.

1. **Start locally.** Let the user select data they have permission to use, a base checkpoint, available memory and a time or energy budget. Keep examples, evaluation data and learned weights local by default. Keep the original checkpoint read-only and make every adaptation removable.
2. **Establish controls.** Compare the unchanged model with examples in its prompt, retrieval from the same material and a conventional low-rank adapter (LoRA). Where resources permit, include ordinary fine-tuning and a small model retrained from scratch. Use the same task splits, prevent overlap between related examples and keep final evaluation separate.
3. **Test what Thales can save.** Try learning gains along a small set of shared directions, then allow the directions to move. Compare circle pairs, globe triples and nested radii against learned unconstrained directions and Cartesian grids at comparable parameter and storage budgets. Test whether shared projections reduce work in the forward pass and whether combining gradients for a shared direction helps the backward pass. Include grouping, indexing and optimizer costs.
4. **Measure learning and answering separately.** Compare CPU and GPU time, peak memory and energy to reach the same held-out task quality. Measure the saved adapter size, switching time and end-to-end inference cost with the same prompts. Report how many requests would offset any extra training or preparation time.
5. **Protect useful capabilities.** Check both the chosen specialty and unrelated tasks for regressions. Use public or synthetic examples for published reproductions. Keep the specialization only when it meets the user's quality and resource constraints. Allow a return to the base model without retraining.

## 6. What counts as a win?

- **Correctness first.** Preserve checkpoint and tokenizer validation. Distinguish exact file recovery, equivalent arithmetic, numerical tolerance, matching output IDs and task quality. Compare intermediate values, logits, ties, stopping behavior and full generations. Investigate the first divergence. Keep approximate modes opt-in.
- **Fair comparisons.** Use the same weights, tokenization, prompt IDs, decoding policy, precision, context, cache policy and hardware where possible. Document conversions and remaining differences. Rotate paired runs, record load and separate cold starts from steady performance. Confirm promising results in fresh independent processes. Report medians, uncertainty and slow responses.
- **Representative workloads.** Keep the original replay for regressions. Use separate held-out English, German, code, math, poetry and reasoning tasks. Test one user, four concurrent users and variable arrivals. Report task-specific quality for other modalities.
- **Real costs.** Measure startup, preparation, time to first token, prompt and decode rates, per-user latency, total throughput, peak process memory, accelerator allocation, disk use and energy per useful answer where available. Keep overlapping memory counters separate.
- **Decision.** Define the primary metric and acceptable tradeoffs before each experiment. Keep a shortcut only when its benefit survives full requests on unseen workloads. Any output difference rules out a claim of identical outputs for that run. Preserve negative results and disclose uncertainty.

## 7. Pursuing the goal

**Keep the mission stable. Let the evidence choose the next milestone.** Each verified improvement becomes the result to beat. A speed record may reveal that memory is now the limiting resource. If so, pursue lower memory use while protecting the speed we gained.

### Choose the next milestone

Start small. Reproduce the [Qwen CPU and Metal controls](https://github.com/ubiubi18/thales-runner/blob/bff2c0ea57c862b1db33db95cea526863707abfe/README.md#try-it) and establish a small DeepSeek baseline. Then choose the most valuable open question from the measurements.

| What we observe | Example of the next milestone |
|---|---|
| One user waits for the first token | Reduce time to first token while preserving generation speed. |
| Four users share a busy GPU | Finish the same requests sooner while protecting the slowest users. |
| A stronger model runs out of memory | Complete a verified workload within the available memory and latency limits. |
| Vocabulary reads dominate | Compare a tuned direct reader with a complete INT8 pass plus exact rescoring. Charge for all reads and setup. |
| The automatic device choice loses time | Narrow the gap to the fastest verified option after calibration and switching costs. |

Prioritize the largest plausible user benefit for the effort required to test it. Revisit a retired approach when a changed condition gives a new prediction to test. Keep outstanding model and device coverage visible. A fast Qwen GPU result leaves DeepSeek and CPU questions open.

### Reward a real improvement

Keep the best verified configuration for each objective, model, hardware setup, workload and correctness requirement. Preserve the original baseline to detect cumulative regressions. Retest both controls under matched conditions. Track the strongest compatible external runner separately.

Before each round, choose one cost to reduce. Use elapsed time for a fixed set of completed requests, peak working memory, energy per verified answer or another directly measured user cost. Set limits for the other metrics based on the workload. Measure variation by repeating the current best. Record the smallest meaningful gain, confidence level, evaluation protocol and run budget before tuning. Keep those rules fixed until the round ends.

**Reward (%) = 100 × (1 − candidate cost / current best cost)**

For example, completing the same requests in 9.2 seconds instead of 10 saves 8% of the time. If confirmed, that configuration becomes the one to beat. An 8.5-second run that drops a request fails. These numbers illustrate the rule.

Promote a candidate only if it passes all checks and the lower end of the paired confidence interval exceeds the agreed minimum gain on fresh, unseen requests. Report the confidence level and all trials. Keep useful tradeoffs as separate options. Compare rewards only within the same objective and workload.

When a model previously failed to fit, verify that it now runs within the limits. That successful run becomes its first baseline. Use the same approach when we extend context or add hardware.

### Test for reward hacking

Actively look for unconventional shortcuts. Spend more time in preparation, change the order of work or combine geometry and resonance. Then ask how a runner could earn the same reward without helping users.

For example, a fitted filter can look efficient when its evaluation examples also appear in calibration. Record overlap by document before fitting. Count the skipped groups as a diagnostic. Reward time saved across the complete request, including the prediction, bounds and verification. If the checks cost more than the work they save, the method loses that round.

Test fresh prompts, genuine shared prefixes and unrelated requests. Check for unfairly warmed caches, shortened answers, omitted setup costs, lower precision, extra memory and requests left waiting. If preparation costs extra time, report how many requests it takes to break even. Keep the final evaluation separate from tuning and replace exposed test cases with fresh ones.

If a loophole works, invalidate the affected score, record the discovery and version the corrected evaluation. Rerun the controls and challenger. Give the discovery credit for improving the benchmark. Keep the evaluator independent of the code being optimized.

### Decide what happens next

- **Win.** Save the verified result, measure the new bottleneck and choose the next objective.
- **Uncertain result.** Identify the smallest check that could settle it. Leave the current best in place.
- **Loss.** Record why it failed and what evidence would justify revisiting it. Move to a different approach.
- **Plateau.** Change the algorithm, model size, context, device or resource constraint. Start a separate comparison when the workload changes.

Pursue the next experiment within the agreed scope and resources without waiting for a new target after every result. Keep one visible progress record with the current objective, baseline, best verified result, evidence, remaining questions and next experiment. Include the reproduction command and the largest limitation. At the end of the agreed research budget, report what changed and leave the next milestone ready.

## 8. Public reproducibility and privacy

A public release requires separate approval. Include only reviewed code, dependency versions, permitted public model identifiers and revisions, public or synthetic inputs, seeds, relative tensor selectors, hardware class and aggregate measurements. Provide a small public example and a second procedure for researchers with their own authorized copy of a large checkpoint. Use `MODEL_DIR` and `RESULTS_DIR` for local locations.

Keep private paths, hostnames, network addresses, account identifiers, credentials, device identifiers, private prompts, raw activations, routing traces, local inventories and unreviewed logs out of the repository. Review metadata and scan the exact files selected for release. Keep model weights separate and respect the applicable licenses.

If a checkpoint cannot be independently obtained, label its measurements as local evidence. Make the method reproducible on public data and state which numerical claims remain unverified elsewhere.
