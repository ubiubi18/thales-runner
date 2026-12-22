# SPDX-License-Identifier: MIT
"""Repack MLX Q4 codes unchanged into a temporary, token-ID-only llama.cpp benchmark file."""

import json
from pathlib import Path
import struct

import gguf
import numpy as np

from compatibility import digest


def repack(source: Path, dest: Path):
    # The caller validates the MLX layout first. Never overwrite an existing file.
    if dest.exists():
        raise FileExistsError(dest)
    with source.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        base = f.tell()
    buf = np.memmap(source, mode="r", dtype=np.uint8)

    def raw(key):
        start, end = header[key]["data_offsets"]
        return buf[base + start:base + end]

    def bf16(key):
        return (raw(key).view("<u2").astype("<u4") << 16).view("<f4")

    def codes(key, start, end):
        packed = raw(key)[start * 16:end * 16].reshape(-1, 16)
        split = np.empty((len(packed), 32), dtype=np.uint8)
        split[:, 0::2] = packed & 15
        split[:, 1::2] = packed >> 4
        return split

    w = gguf.GGUFWriter(dest, "qwen3")
    w.add_name("Qwen3-0.6B MLX Q4 token-ID replay")
    w.add_tokenizer_model("none")
    w.add_vocab_size(151936)
    w.add_context_length(32768)
    w.add_embedding_length(1024)
    w.add_block_count(28)
    w.add_feed_forward_length(3072)
    w.add_head_count(16)
    w.add_head_count_kv(8)
    w.add_key_length(128)
    w.add_value_length(128)
    w.add_rope_dimension_count(128)
    w.add_rope_freq_base(1_000_000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 28)
    names = {key: mapping.get_name(key, try_suffixes=(".weight",))
             for key in header if key.endswith(".weight")}
    if None in names.values() or len(set(names.values())) != 310:
        raise ValueError("Unexpected Qwen3 tensor mapping.")
    for key, name in sorted(names.items()):
        if header[key]["dtype"] == "BF16":
            w.add_tensor(name, bf16(key))
            continue
        rows, _ = header[key]["shape"]
        n = len(raw(key)) // 16
        blocks = np.empty((n, 20), dtype=np.uint8)
        for column, suffix in [(0, "scales"), (2, "biases")]:
            x = bf16(key.removesuffix("weight") + suffix)
            half = x.astype("<f2")
            if not np.array_equal(x, half.astype("<f4")):
                raise ValueError(f"{key} has a {suffix} value that needs rounding.")
            # Two 32-code Q4_1 blocks share the original 64-code scale and bias.
            blocks[:, column:column + 2] = half.repeat(2).view(np.uint8).reshape(-1, 2)
        for start in range(0, n, 32768):
            q = codes(key, start, start + 32768)
            blocks[start:start + len(q), 4:] = q[:, :16] | (q[:, 16:] << 4)
        w.add_tensor(name, blocks.reshape(rows, -1), raw_dtype=gguf.GGMLQuantizationType.Q4_1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Verify the serialized file with gguf's own independent Q4_1 dequantizer.
    reader = gguf.GGUFReader(dest)
    tensors = {t.name: t for t in reader.tensors}
    if set(tensors) != set(names.values()):
        raise ValueError("Unexpected GGUF tensor set.")
    checked = 0
    for key, name in names.items():
        data = tensors[name].data
        if header[key]["dtype"] == "BF16":
            if not np.array_equal(data, bf16(key)):
                raise ValueError(f"{name} normalization changed.")
            checked += data.size
            continue
        group = key.removesuffix("weight")
        scales = bf16(group + "scales")
        biases = bf16(group + "biases")
        blocks = data.reshape(-1, 20)
        if len(blocks) != 2 * len(scales):
            raise ValueError(f"Incorrect number of blocks in {name}.")
        for start in range(0, len(blocks), 32768):
            end = min(start + 32768, len(blocks))
            q = codes(key, start, end).reshape(-1, 64)
            original = q * scales[start // 2:end // 2, None] + biases[start // 2:end // 2, None]
            restored = gguf.dequantize(blocks[start:end], gguf.GGMLQuantizationType.Q4_1)
            if not np.array_equal(original, restored.reshape(-1, 64)):
                raise ValueError(f"{name} differs from MLX after repacking.")
            checked += original.size
    return dict(gguf_sha256=digest(dest), gguf_bytes=dest.stat().st_size,
                checked_parameters=checked, tensors=len(tensors))
