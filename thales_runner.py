# SPDX-License-Identifier: MIT
"""Inspect or run an MLX affine-Q4 Qwen3-0.6B checkpoint on Apple Silicon."""

import argparse
import json
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

from compatibility import digest, inspect
from workload import ROOT, prompts, summary

CPU = ("direct", "directions")
METAL = ("direct", "mlx-lm", "mlx-sync", "metal-head", "metal-all")


def native(args, work, inputs, eos):
    (work / "cache/plain.safetensors").symlink_to(args.weights.resolve())
    binary = work / "qwen3"
    source = "sessions.cpp" if inputs is None else "complete.cpp"
    flags = ["-DTHALES_DIRECTIONS"] if args.kernel == "directions" else []
    subprocess.run(["clang++", *flags, "-std=c++17", "-O3", "-mcpu=apple-m1",
                    "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "native" / source), "-o", str(binary)], check=True)
    if inputs is not None:
        tokens = " ".join(str(token) for column in zip(*inputs, strict=True) for token in column)
        text = subprocess.check_output(
            [binary, str(len(inputs)), str(len(inputs[0])), str(args.tokens), str(eos)],
            cwd=work, input=tokens, text=True)
        return [list(map(int, row.split())) for row in text.splitlines()]
    (work / "local").mkdir()
    (work / "local/follow.u32").write_bytes(b"".join(struct.pack("<24I", *r) for r in prompts()))
    runs = []
    for _ in range(args.runs):
        row = json.loads(subprocess.check_output([binary, str(args.streams)], cwd=work))
        if row["batch"] != args.streams or row["skipped"] != 128:
            raise RuntimeError("Unexpected CPU stream count or prefix reuse.")
        if runs and row["ids"] != runs[0]["ids"]:
            raise RuntimeError("Unstable greedy generation.")
        runs.append(row)
    return summary(runs[0]["ids"], [r["total_ms"] / 1000 for r in runs],
                   max(r["rss"] for r in runs))


def select_device(args):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Inference needs native Apple Silicon macOS. Inspection is portable.")
    if args.device == "auto" and args.kernel == "directions":
        args.device = "cpu"
    if args.device != "cpu":
        try:
            import mlx.core as mx
            import mlx_lm  # noqa: F401
            available = mx.metal.is_available()
        except ImportError:
            available = False
        if not available and args.device == "metal":
            raise ValueError("Metal requires MLX, MLX-LM and a supported Apple GPU.")
        args.device = "metal" if available else "cpu"
    if args.kernel == "auto":
        args.kernel = "direct"
    choices = CPU if args.device == "cpu" else METAL
    if args.kernel not in choices:
        raise ValueError(f"{args.device} supports {', '.join(choices)}.")
    if args.prompt is not None and args.kernel in ("mlx-lm", "mlx-sync"):
        raise ValueError("MLX control paths are for the fixed benchmark only.")


def run(args):
    tokenizer = args.tokenizer or args.weights.with_name("tokenizer.json")
    if args.inspect:
        return inspect(args.weights, tokenizer=tokenizer) | {"sha256": digest(args.weights)}
    select_device(args)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "cache").mkdir()
        index = work / "cache/plain.idx" if args.device == "cpu" else None
        info = inspect(args.weights, tokenizer=tokenizer, index_path=index)
        inputs = None
        if args.prompt is not None:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tokenizer))
            inputs = [tok.encode(text, add_special_tokens=False).ids for text in args.prompt]
            if (not inputs[0] or len({len(r) for r in inputs}) != 1
                    or len(inputs[0]) + args.tokens > 64 or args.tokens < 1
                    or len(inputs) != args.streams or args.streams not in (1, 4) or args.runs != 1):
                raise ValueError("Use one or four nonempty, equal-token-length prompts and one run. "
                                 "Allow at least one new token and at most 64 total tokens per prompt.")
        if args.device == "cpu":
            result = native(args, work, inputs, info["eos_token_id"])
        else:
            from metal import execute
            result = execute(args, inputs, info["eos_token_id"])
        if inputs is not None:
            completed = [text + tok.decode(ids) for text, ids in zip(args.prompt, result, strict=True)]
            return completed[0] if len(completed) == 1 else completed
        precision = "fp32" if args.device == "cpu" or args.precision == "fp32" else "bf16"
        return dict(device=args.device, kernel=args.kernel, streams=args.streams,
                    precision=precision, reused_prefix_tokens=128, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Local model.safetensors")
    parser.add_argument("--tokenizer", type=Path, help="Defaults to adjacent tokenizer.json")
    parser.add_argument("--inspect", action="store_true", help="Validate layout and print file digest")
    parser.add_argument("--device", choices=("auto", "cpu", "metal"), default="auto")
    parser.add_argument("--kernel", choices=("auto", *CPU, *METAL[1:]), default="auto")
    parser.add_argument("--precision", choices=("native", "fp32"), default="native",
                        help="CPU computes in FP32. Metal defaults to BF16 and can widen to FP32.")
    parser.add_argument("--streams", type=int, choices=(1, 4), help="Default 4 for benchmark, prompt count for text")
    parser.add_argument("--prompt", action="append", help="Supply once or four times for equal-length inputs")
    parser.add_argument("--tokens", type=int, default=8, help="New tokens for --prompt")
    parser.add_argument("--runs", "--pairs", type=int, default=1, help="Timed passes after warmup")
    args = parser.parse_args()
    args.streams = args.streams or (len(args.prompt) if args.prompt else 4)
    if args.runs < 1 or (args.inspect and args.prompt is not None):
        parser.error("Choose at least one run. Inspection and completion are separate actions.")
    try:
        result = run(args)
    except (OSError, ImportError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(result if isinstance(result, str) else json.dumps(result))


if __name__ == "__main__":
    main()
