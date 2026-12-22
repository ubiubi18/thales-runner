# SPDX-License-Identifier: MIT
"""Validate an ordinary MLX affine-Q4 Qwen3-0.6B file before native access."""

import hashlib
import json
from pathlib import Path
import struct


TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SHAPE = dict(hidden_size=1024, intermediate_size=3072, head_dim=128,
             num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
             vocab_size=151936, tie_word_embeddings=True, hidden_act="silu",
             rms_norm_eps=1e-6, rope_theta=1000000, model_type="qwen3")
TYPES = {"BF16": 2, "U32": 4}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key.")
    return result


def inspect(weights, *, tokenizer=None, index_path=None):
    weights = Path(weights)
    config_path = next((p for p in (weights.parent / "config.json", weights.parent.parent / "config.json")
                        if p.is_file()), None)
    if config_path is None:
        raise ValueError("Missing config.json beside the weights or in their parent directory.")
    config = json.loads(config_path.read_text(), object_pairs_hook=unique_keys)
    if not isinstance(config, dict):
        raise ValueError("Invalid model configuration.")
    for key, value in SHAPE.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported Qwen3 layout: {key} must be {value}.")
    for key, value in {"attention_bias": False, "use_sliding_window": False,
                       "rope_scaling": None}.items():
        if config.get(key, value) != value:
            raise ValueError(f"Unsupported Qwen3 layout: {key} must be {value}.")
    if config.get("architectures") != ["Qwen3ForCausalLM"]:
        raise ValueError("Unsupported model architecture.")
    for key in ("quantization", "quantization_config"):
        q = config.get(key)
        if not isinstance(q, dict) or q.get("bits") != 4 or q.get("group_size") != 64 or q.get("mode", "affine") != "affine":
            raise ValueError(f"Expected MLX affine Q4, group size 64 in {key}.")
    if config.get("eos_token_id") not in (151643, 151645):
        raise ValueError("Unsupported end-of-sequence token ID.")
    if tokenizer is not None:
        if not tokenizer.is_file() or digest(tokenizer) != TOKENIZER_SHA:
            raise ValueError("The tokenizer must match the verified Qwen3 tokenizer byte for byte.")
    size = weights.stat().st_size
    with weights.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header.")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length < 10_000_000 or 8 + length > size:
            raise ValueError("Invalid safetensors header length.")
        header = json.loads(stream.read(length), object_pairs_hook=unique_keys)
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header.")
    metadata = header.pop("__metadata__", None)
    if not isinstance(metadata, dict) or metadata.get("format") != "mlx":
        raise ValueError("Expected an MLX safetensors file.")
    expected = {}

    def matrix(base, rows, cols):
        expected[base + ".weight"] = ("U32", [rows, cols // 8])
        for suffix in ("scales", "biases"):
            expected[base + "." + suffix] = ("BF16", [rows, cols // 64])

    matrix("model.embed_tokens", 151936, 1024)
    for i in range(28):
        root = f"model.layers.{i}."
        for name, n in (("input_layernorm", 1024), ("post_attention_layernorm", 1024),
                        ("self_attn.q_norm", 128), ("self_attn.k_norm", 128)):
            expected[root + name + ".weight"] = ("BF16", [n])
        for name, rows, cols in (("q", 2048, 1024), ("k", 1024, 1024),
                                 ("v", 1024, 1024), ("o", 1024, 2048)):
            matrix(root + "self_attn." + name + "_proj", rows, cols)
        for name, rows, cols in (("gate", 3072, 1024), ("up", 3072, 1024),
                                 ("down", 1024, 3072)):
            matrix(root + "mlp." + name + "_proj", rows, cols)
    expected["model.norm.weight"] = ("BF16", [1024])
    if set(header) != set(expected) or len(expected) != 704:
        missing = sorted(set(expected) - set(header))
        extra = sorted(set(header) - set(expected))
        raise ValueError(f"Tensor names differ from the supported layout. Missing {missing[:2]}, extra {extra[:2]}.")
    ranges = []
    for name, (dtype, shape) in expected.items():
        entry = header[name]
        if not isinstance(entry, dict) or entry.get("dtype") != dtype or entry.get("shape") != shape:
            raise ValueError(f"Unsupported tensor dtype or shape: {name}.")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(v) is int for v in offsets):
            raise ValueError(f"Invalid byte range: {name}.")
        start, end = offsets
        count = 1
        for dim in shape:
            count *= dim
        if start < 0 or end - start != count * TYPES[dtype] or 8 + length + end > size or (8 + length + start) % TYPES[dtype]:
            raise ValueError(f"Invalid byte range or alignment: {name}.")
        ranges.append((start, end))
    ranges.sort()
    if ranges[0][0] != 0 or ranges[-1][1] != size - 8 - length or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Tensor byte ranges overlap or leave gaps.")
    if index_path is not None:
        # Insertion order above matches the native reader, independent of file order.
        offsets = [8 + length + header[name]["data_offsets"][0] for name in expected]
        index_path.write_bytes(struct.pack("<8sQQQ704Q", b"AXINDEX1", size, 0, len(offsets), *offsets))
    return {"tensors": len(expected), "bytes": size,
            "eos_token_id": config["eos_token_id"]}
