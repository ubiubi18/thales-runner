# SPDX-License-Identifier: MIT
"""Offline contract checks. Set THALES_BASE_MODEL to add the public CPU replay."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from compatibility import SHAPE, digest, inspect
from workload import ROOT, prompts

BASE_SHA = "df1aeafa086693e0db298ae84a3dac272c021f82d2a446772e0d8e05b00bcaae"
TOKEN_SHA = "60a7f98177347fef2b2960f1cce9cba6b03de82fb9728ec05a216124ce435aaa"


class RunnerTests(unittest.TestCase):
    def test_invalid_inputs_never_produce_a_native_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = directory / "model.safetensors"
            index = directory / "model.idx"
            quant = {"bits": 4, "group_size": 64, "mode": "affine"}
            config = dict(SHAPE, architectures=["Qwen3ForCausalLM"], eos_token_id=151643,
                          quantization=quant, quantization_config=quant)
            (directory / "config.json").write_text(json.dumps(config))
            for header, reason in [(b"", "header length"), (b"[]", "Invalid safetensors"),
                                   (b'{"x":0,"x":1}', "Duplicate JSON"),
                                   (b'{"__metadata__":{"format":"mlx"}}', "Tensor names")]:
                with self.subTest(header=header):
                    model.write_bytes(struct.pack("<Q", len(header)) + header)
                    with self.assertRaisesRegex(ValueError, reason):
                        inspect(model, index_path=index)
                    self.assertFalse(index.exists())
            config["hidden_size"] = 2048
            (directory / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                inspect(model, index_path=index)
            self.assertFalse(index.exists())

    def test_workload(self):
        rows = prompts()
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(map(len, rows)), 288)
        shared = [next(j for j, pair in enumerate(zip(r, prev)) if pair[0] != pair[1])
                  for r, prev in zip(rows[4:], rows)]
        self.assertEqual(shared, [16] * 8)

    @unittest.skipUnless(os.environ.get("THALES_BASE_MODEL"), "Optional Apple Silicon integration test")
    def test_single_and_four_stream_cpu_outputs(self):
        model = Path(os.environ["THALES_BASE_MODEL"])
        self.assertEqual(digest(model), BASE_SHA)
        for lanes in (1, 4):
            output = subprocess.check_output([sys.executable, ROOT / "thales_runner.py", model,
                                              "--device", "cpu", "--streams", str(lanes)])
            result = json.loads(output)
            self.assertEqual(result["streams"], lanes)
            self.assertEqual(result["reused_prefix_tokens"], 128)
            self.assertEqual(result["token_sha256"], TOKEN_SHA)


if __name__ == "__main__":
    unittest.main()
