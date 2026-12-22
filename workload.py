# SPDX-License-Identifier: MIT
"""Fixed requests and common measurement format."""

import hashlib
import json
from pathlib import Path
import statistics
import struct

ROOT = Path(__file__).resolve().parent


def prompts():
    rows = json.loads((ROOT / "prompts.json").read_text())
    if len(rows) != 12 or any(len(r) != 24 or any(type(i) is not int or not 0 <= i < 151936
                                                 for i in r) for r in rows):
        raise ValueError("Expected 12 prompts of 24 valid input tokens each.")
    if any(r[:16] != prev[:16] or r[16] == prev[16] for prev, r in zip(rows, rows[4:])):
        raise ValueError("Each follow-up must share exactly 16 prefix tokens.")
    return rows


def summary(ids, seconds, peak_bytes, **extras):
    if len(ids) != 96 or any(not 0 <= i < 151936 for i in ids):
        raise RuntimeError("Incomplete or invalid token outputs.")
    return dict(seconds=seconds, tokens_per_second=96 / statistics.median(seconds),
                peak_process_mib=peak_bytes / 2**20, ids=ids,
                token_sha256=hashlib.sha256(struct.pack("<96I", *ids)).hexdigest(),
                **extras)
