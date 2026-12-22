# SPDX-License-Identifier: MIT
"""Two MLX-LM controls and a short, fixed-length Apple GPU scheduler."""

from contextlib import contextmanager
import resource
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs

from compatibility import SHAPE
from workload import prompts, summary


def load(path, fp32):
    config = dict(SHAPE, max_position_embeddings=32768)
    model = Model(ModelArgs.from_dict(config))
    nn.quantize(model, bits=4, group_size=64)
    weights = mx.load(str(path))
    if fp32:
        weights = {k: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v
                   for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


@contextmanager
def projections(kernel, lanes):
    """Temporarily intercept compatible Q4 operations in this single-process CLI."""
    stats = {"calls": 0}
    if kernel not in ("metal-head", "metal-all"):
        yield stats
        return
    from metal_directions import lookup
    original = mx.quantized_matmul

    def dispatch(x, w, scales, biases=None, **kw):
        if (x.size // x.shape[-1] <= lanes and (kernel == "metal-all" or w.shape[0] == 151936)
                and kw.get("transpose", True) and kw.get("group_size") == 64
                and kw.get("bits") == 4 and kw.get("mode", "affine") == "affine"
                and biases is not None):
            stats["calls"] += 1
            return lookup(x, w, scales, biases)
        return original(x, w, scales, biases, **kw)

    mx.quantized_matmul = dispatch
    try:
        yield stats
    finally:
        mx.quantized_matmul = original
    if not stats["calls"]:
        raise RuntimeError("The selected Metal lookup kernel was never reached.")


def trim(cache, prefix):
    for layer in cache:
        layer.trim(layer.offset - prefix)
        if layer.offset != prefix:
            raise RuntimeError("Unexpected MLX cache state.")


def standard(model, rows, lanes):
    """Public MLX-LM generation API, keeping the same shared prefix per request."""
    stream = mx.default_stream(mx.gpu)
    result = [[] for _ in rows]
    batch = BatchGenerator(model, stream=stream) if lanes == 4 else None
    try:
        for base in range(0, 4, lanes):
            caches = [make_prompt_cache(model) for _ in range(lanes)]
            for turn in range(3):
                i = 4 * turn + base
                prefix = 16 if turn else 0
                for cache in caches:
                    trim(cache, prefix)
                inputs = [r[prefix:] for r in rows[i:i + lanes]]
                if batch is None:
                    result[i] = [int(token) for token, _ in generate_step(
                        mx.array(inputs[0], dtype=mx.uint32), model, stream=stream,
                        max_tokens=8, prompt_cache=caches[0])]
                    continue
                uids = batch.insert(inputs, [8] * lanes, caches=caches)
                slots = {uid: j for j, uid in enumerate(uids)}
                caches = [None] * lanes
                while generated := batch.next_generated():
                    for row in generated:
                        slot = slots[row.uid]
                        result[i + slot].append(int(row.token))
                        if row.finish_reason is not None:
                            caches[slot] = row.prompt_cache
                if any(c is None for c in caches):
                    raise RuntimeError("MLX-LM did not return all prompt caches.")
    finally:
        if batch is not None:
            batch.close()
    return result


def next_token(model, ids, cache):
    hidden = model.model(ids, cache=cache)[:, -1:, :]
    return mx.argmax(model.model.embed_tokens.as_linear(hidden), axis=-1)


def fixed(model, rows, lanes, sync):
    """Score only the final position. Queue eight greedy steps, then read the IDs."""
    result = [[] for _ in rows]
    cache = make_prompt_cache(model)
    for layer in cache:
        layer.step = 32
    for base in range(0, 4, lanes):
        for turn in range(3):
            i = 4 * turn + base
            prefix = 16 if turn else 0
            trim(cache, prefix)
            ids = mx.array([r[prefix:] for r in rows[i:i + lanes]], dtype=mx.uint32)
            outputs = []
            for _ in range(8):
                ids = next_token(model, ids, cache)
                if sync:
                    mx.eval(ids)
                else:
                    mx.async_eval(ids)
                outputs.append(ids)
            result[i:i + lanes] = mx.concatenate(outputs, axis=1).tolist()
    return result


def complete(model, inputs, steps, eos):
    cache = make_prompt_cache(model)
    for layer in cache:
        layer.step = 64
    ids = mx.array(inputs, dtype=mx.uint32)
    result = [[] for _ in inputs]
    finished = set()
    for start in range(0, steps, 8):
        outputs = []
        for _ in range(min(8, steps - start)):
            ids = next_token(model, ids, cache)
            mx.async_eval(ids)
            outputs.append(ids)
        for lane, tokens in enumerate(mx.concatenate(outputs, axis=1).tolist()):
            if lane in finished:
                continue
            for token in tokens:
                if token in (151643, eos):
                    finished.add(lane)
                    break
                result[lane].append(token)
        if len(finished) == len(inputs):
            break
    return result


def execute(args, inputs, eos):
    mx.set_default_device(mx.gpu)
    model = load(args.weights, args.precision == "fp32")
    with projections(args.kernel, args.streams) as stats:
        if inputs is not None:
            return complete(model, inputs, args.tokens, eos)
        rows = prompts()

        def run():
            stats["calls"] = 0
            mx.synchronize()
            start = time.perf_counter()
            if args.kernel == "mlx-lm":
                result = standard(model, rows, args.streams)
            else:
                result = fixed(model, rows, args.streams, args.kernel == "mlx-sync")
            mx.synchronize()
            seconds = time.perf_counter() - start
            if len(result) != 12 or any(len(row) != 8 for row in result):
                raise RuntimeError("Expected 12 complete eight-token requests.")
            return seconds, [token for row in result for token in row]

        _, ids = run()
        mx.reset_peak_memory()
        times = []
        for _ in range(args.runs):
            elapsed, new_ids = run()
            if new_ids != ids:
                raise RuntimeError("Unstable greedy generation.")
            times.append(elapsed)
        return summary(ids, times, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       peak_mlx_mib=mx.get_peak_memory() / 2**20, lookup_calls=stats["calls"])
