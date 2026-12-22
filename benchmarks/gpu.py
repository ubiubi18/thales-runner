# SPDX-License-Identifier: MIT
"""Counterbalanced Apple GPU comparisons. Each engine runs in a fresh process."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

from compatibility import digest, inspect
from workload import ROOT, prompts, summary


def gpu_load():
    info = subprocess.check_output(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"], text=True)
    found = re.search(r'"Device Utilization %"=(\d+)', info)
    return int(found[1]) if found else None


def quiet_window(limit):
    if limit is None:
        return None
    samples = []
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        load = gpu_load()
        if load is None:
            raise RuntimeError("No Apple GPU utilization counter. Omit --idle-below.")
        samples = (samples + [load])[-3:]
        if len(samples) == 3 and max(samples) < limit:
            return samples
        time.sleep(0.6 if load < limit else 2)
    raise RuntimeError("No quiet GPU window for 30 minutes. Partial measurements retained.")


def prepare_llama(src, weights, work):
    # gguf-py comes from the same llama.cpp checkout as the compiled library.
    sys.path.insert(0, str(src / "gguf-py"))
    from benchmarks.repack import repack
    lib = src / "build/bin"
    subprocess.run(["clang++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-I", src / "include", "-I", src / "ggml/include",
                    ROOT / "benchmarks/llama_metal.cpp", "-L", lib,
                    f"-Wl,-rpath,{lib}", "-lllama", "-o", work / "control"], check=True)
    return repack(weights, work / "control.gguf")


def llama(work, lanes, runs):
    p = subprocess.run([work / "control", work / "control.gguf", str(lanes), str(runs)],
                       text=True, input=" ".join(str(t) for r in prompts() for t in r),
                       capture_output=True)
    if p.returncode or "offloaded 29/29 layers to GPU" not in p.stderr or "MTL0" not in p.stderr:
        raise RuntimeError("Expected llama.cpp Metal offload of all 29 layers.\n" + p.stderr[-2000:])
    row = json.loads(p.stdout)
    return summary(row["ids"], row["seconds"], row["rss"], device="metal",
                   precision="Q4_1", kernel="llama.cpp", streams=lanes,
                   reused_prefix_tokens=128, gpu_layers=29)


def measure(args, work, kernel, lanes):
    if kernel == "llama.cpp":
        return llama(work, lanes, args.runs)
    command = [sys.executable, ROOT / "thales_runner.py", args.weights, "--device", "metal",
               "--kernel", kernel, "--runs", str(args.runs), "--streams", str(lanes)]
    if args.suite == "fp32":
        command.extend(["--precision", "fp32"])
    return json.loads(subprocess.check_output(command))


def summarize(data):
    for lanes in (1, 4):
        rows = [r for r in data["sessions"] if r["streams"] == lanes]
        ref = next(r["ids"] for r in rows if r["kernel"] == "direct")
        for kernel in data["engines"]:
            group = [r for r in rows if r["kernel"] == kernel]
            seconds = [t for r in group for t in r["seconds"]]
            if len(group) != data["rounds"] or len(seconds) != data["rounds"] * data["runs"]:
                raise RuntimeError("Incomplete benchmark.")
            ids = group[0]["ids"]
            if any(r["ids"] != ids for r in group):
                raise RuntimeError(f"Unstable {kernel} outputs between processes.")
            matches = [a == b for a, b in zip(ref, ids, strict=True)]
            yield dict(streams=lanes, kernel=kernel, tokens_per_second=96 / statistics.median(seconds),
                       median_seconds=statistics.median(seconds),
                       min_tps=96 / max(seconds), max_tps=96 / min(seconds),
                       median_peak_process_mib=statistics.median(r["peak_process_mib"] for r in group),
                       median_peak_mlx_mib=(statistics.median(r["peak_mlx_mib"] for r in group)
                                           if "peak_mlx_mib" in group[0] else None),
                       matches_direct=sum(matches), matching_first_tokens=sum(matches[::8]),
                       matching_replies=sum(all(matches[i:i + 8]) for i in range(0, 96, 8)))


def order(engines, i):
    # Rotate starting engines and reverse the second half of a four-engine block.
    if len(engines) == 4:
        return [engines[(i + j) % 4] for j in (0, 1, 3, 2)]
    shift = i % len(engines)
    return engines[shift:] + engines[:shift]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New results JSON file")
    parser.add_argument("--llama", type=Path, help="Built llama.cpp checkout (standard suite)")
    parser.add_argument("--suite", choices=["standard", "fp32", "directions"], default="standard")
    parser.add_argument("--rounds", type=int, default=4, help="Processes per engine per stream count")
    parser.add_argument("--runs", type=int, default=3, help="Timed sessions per process")
    parser.add_argument("--idle-below", type=int, help="Wait for three consecutive low GPU load samples")
    args = parser.parse_args()
    if min(args.runs, args.rounds) < 1 or (args.idle_below is not None and not 1 <= args.idle_below <= 100):
        parser.error("Use positive counts and a GPU threshold in 1..100.")
    if args.llama and args.suite != "standard":
        parser.error("The llama.cpp control belongs to the standard suite.")
    if args.out.exists():
        parser.error("Choose a new output file.")
    inspect(args.weights, tokenizer=args.weights.with_name("tokenizer.json"))
    engines = ["direct", "mlx-lm", "mlx-sync"]
    if args.suite == "directions":
        engines = ["direct", "metal-head", "metal-all"]
    if args.llama:
        engines.append("llama.cpp")
    data = dict(suite=args.suite, engines=engines, runs=args.runs, rounds=args.rounds,
                model_sha256=digest(args.weights), prompts_sha256=digest(ROOT / "prompts.json"),
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                             text=True).strip(),
                macos=platform.mac_ver()[0], python=platform.python_version(),
                packages={name: version(name) for name in ("mlx", "mlx-lm")},
                idle_below=args.idle_below, sessions=[])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.llama:
            data["repack"] = prepare_llama(args.llama.resolve(), args.weights, work)
        with args.out.open("x") as f:
            for i in range(args.rounds):
                for lanes in ((1, 4) if i % 2 == 0 else (4, 1)):
                    for kernel in order(engines, i):
                        before = quiet_window(args.idle_below)
                        start = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        row = measure(args, work, kernel, lanes)
                        if (row["streams"], row["kernel"]) != (lanes, kernel):
                            raise RuntimeError("The engine did not run the requested configuration.")
                        data["sessions"].append(dict(round=i + 1, start_utc=start, gpu_before=before, **row))
                        print(i + 1, lanes, kernel, round(row["tokens_per_second"], 2),
                              row["token_sha256"][:12], flush=True)
                        f.seek(0)
                        json.dump(data, f, indent=2)
                        f.truncate()
                        f.flush()
            data["summary"] = list(summarize(data))
            f.seek(0)
            json.dump(data, f, indent=2)
            f.truncate()
            f.write("\n")


if __name__ == "__main__":
    main()
