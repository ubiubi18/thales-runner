"""Experimental MLX Metal direction reuse for affine Q4, group size 64."""
from functools import lru_cache
from math import gcd
import mlx.core as mx


@lru_cache(maxsize=1)
def geometry():
    keys = {(0, 0): 0}
    routes = []
    for code in range(256):
        a, b = code % 16, code // 16
        length = gcd(a, b) or 1
        key = (a // length, b // length)
        idx = keys.setdefault(key, len(keys))
        routes.append(idx | (length << 8))
    assert len(keys) == 146
    axes = [a + 16 * b for a, b in keys]
    return mx.array(axes, mx.uint8), mx.array(routes, mx.uint16)


# For each input pair a 256-thread group evaluates 145 primitive integer
# directions and zero. One barrier lets every byte use its primitive score.
_make = mx.fast.metal_kernel(
    name="direction_scores_q4",
    input_names=["act", "axes", "routes"], output_names=["scores", "offsets"],
    source=r"""
    const uint j = thread_position_in_threadgroup.x;
    const uint p = threadgroup_position_in_grid.x;
    threadgroup float shared[146];
    if (j < 146) {
        uint pair = axes[j];
        float x = float(act[p*2]), y = float(act[p*2+1]);
        shared[j] = float(pair & 15u)*x + float(pair >> 4)*y;
        if (j == 0) offsets[p] = x + y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort r = routes[j];
    scores[p*256+j] = shared[r & 255] * float(r >> 8);
    """)

# Each SIMD group computes one row. The same scores serve all output rows.
_dot = mx.fast.metal_kernel(
    name="reused_affine_q4",
    input_names=["scores", "offsets", "packed", "scales", "biases"],
    output_names=["out"],
    source=r"""
    const uint row = thread_position_in_grid.x / 32;
    const uint lane = thread_position_in_grid.x % 32;
    const uint batch = thread_position_in_grid.y;
    const device uchar *bytes = reinterpret_cast<const device uchar *>(packed);
    float acc = 0.0f;
    for (uint group = 0; group < GROUPS; ++group) {
        const uint pos = group*32 + lane;
        const uint p = batch*GROUPS*32 + pos;
        const uint k = row*GROUPS + group;
        const uchar pair = bytes[row*GROUPS*32 + pos];
        acc += scores[256*p+pair] * float(scales[k]) + offsets[p]*float(biases[k]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0) out[batch*ROWS + row] = T(sum);
    """)


def lookup(x, weight, scales, biases):
    width = x.shape[-1]
    count = x.size // width
    rows = weight.shape[0]
    groups = width // 64
    if (width % 64 or weight.shape != (rows, width//8) or weight.dtype != mx.uint32
            or scales.shape != (rows, groups) or biases.shape != scales.shape
            or x.dtype != scales.dtype or x.dtype != biases.dtype):
        raise ValueError("Expected affine MLX Q4 with matching activation and scale types")
    pairs = count * width // 2
    scores, offsets = _make(inputs=[x, *geometry()], grid=(pairs*256, 1, 1),
        threadgroup=(256, 1, 1), output_shapes=[(pairs, 256), (pairs,)],
        output_dtypes=[mx.float32, mx.float32])
    return _dot(inputs=[scores, offsets, weight, scales, biases],
        template=[("GROUPS", groups), ("ROWS", rows), ("T", x.dtype)],
        grid=(rows*32, count, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*x.shape[:-1], rows)], output_dtypes=[x.dtype])[0]
