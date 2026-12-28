# SPDX-License-Identifier: Apache-2.0
# The two Metal kernels and the sibling rotation are adapted from MTPLX
# (mtplx/kernels/ternary_qmv, mtplx/kernels/hadamard_rotate and
# mtplx/models/prism_hadamard_qwen35.py), Copyright 2026 MTPLX Contributors,
# Apache-2.0.
"""Fast projections for Prism Hadamard packs (Ternary Bonsai 2).

mlx-vlm runs each packed projection as a four-op rotation of the activation and
a stock 2-bit affine ``quantized_matmul``. Here:

* the rotation is one launch with the same bits, shared by sibling projections
  that read the same activation (q/k/v, gate/up, qkv/z);
* up to ``MAX_ROWS`` float16 rows take a ternary kernel that decodes each weight
  word once for all rows and never reads the biases (``-scales`` in a ternary
  pack). Its float32 sums run in another order than stock's, and a row's result
  does not depend on the number of rows.

Everything else keeps the stock product.
"""

from __future__ import annotations

import functools
import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

MAX_ROWS = 4
_BLOCK = 1024
# Smaller matrices do not fill the GPU; the stock kernel is as fast.
_MIN_OUTPUTS = 2048
# Output rows per simdgroup and simdgroups per threadgroup. On an M4 Pro 2x2,
# 2x4 and 2x8 tie, and four rows per simdgroup run at half of stock.
_ROWS, _SIMDGROUPS = 2, 4
_SIBLINGS = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("in_proj_qkv", "in_proj_z"),
)

_TERNARY_HEADER = """
inline void ternary_h2dec(uint u, thread half2* q) {
  // Codes j (low half) and j + 8 (high half) of one packed word as exact
  // half integers minus one: a weight is scale * (code - 1).
  uint u6 = u >> 6;
  q[0] = as_type<half2>((u  & 0x00030003u) | 0x64006400u) - half2(1025.0h);
  q[1] = as_type<half2>((u  & 0x000C000Cu) | 0x5C005C00u) - half2(257.0h);
  q[2] = as_type<half2>((u  & 0x00300030u) | 0x54005400u) - half2(65.0h);
  q[3] = as_type<half2>((u  & 0x00C000C0u) | 0x4C004C00u) - half2(17.0h);
  q[4] = as_type<half2>((u  & 0x03000300u) | 0x44004400u) - half2(5.0h);
  q[5] = as_type<half2>((u6 & 0x00300030u) | 0x54005400u) - half2(65.0h);
  q[6] = as_type<half2>((u6 & 0x00C000C0u) | 0x4C004C00u) - half2(17.0h);
  q[7] = as_type<half2>((u6 & 0x03000300u) | 0x44004400u) - half2(5.0h);
}
"""

_TERNARY_SOURCE = """
  const int K = x_shape[x_ndim - 1];
  const int N = w_shape[0];
  const int KW = K / 16;
  const int KG = K / 128;
  const uint lane = thread_index_in_simdgroup;
  const uint sgi = simdgroup_index_in_threadgroup;
  const int row0 = ((int)threadgroup_position_in_grid.y * SG + (int)sgi) * R;
  const device uint* wq = w + (size_t)row0 * KW + lane;
  const device half* sp = scales + (size_t)row0 * KG + lane / 8;
  const device half* xp = x + lane * 16;
  float acc[R][M];
  for (int r = 0; r < R; ++r) {
    for (int m = 0; m < M; ++m) {
      acc[r][m] = 0.0f;
    }
  }
  for (int k = 0; k < K; k += 512) {
    uint wv[R];
    float sc[R];
    for (int r = 0; r < R; ++r) {
      wv[r] = wq[(size_t)r * KW];
      sc[r] = float(sp[(size_t)r * KG]);
    }
    // Decode and widen each code once per block; every activation row
    // reuses it (one float2 FMA per code pair per row after this).
    float2 qf[R][8];
    for (int r = 0; r < R; ++r) {
      half2 q[8];
      ternary_h2dec(wv[r], q);
      for (int j = 0; j < 8; ++j) {
        qf[r][j] = float2(q[j]);
      }
    }
    for (int m = 0; m < M; ++m) {
      const device half* xr = xp + (size_t)m * K + k;
      float2 xf[8];
      for (int j = 0; j < 8; ++j) {
        xf[j] = float2(float(xr[j]), float(xr[j + 8]));
      }
      for (int r = 0; r < R; ++r) {
        float2 a = qf[r][0] * xf[0];
        for (int j = 1; j < 8; ++j) {
          a = fma(qf[r][j], xf[j], a);
        }
        acc[r][m] += sc[r] * (a.x + a.y);
      }
    }
    wq += 32;
    sp += 4;
  }
  for (int r = 0; r < R; ++r) {
    for (int m = 0; m < M; ++m) {
      float v = simd_sum(acc[r][m]);
      if (lane == 0) {
        y[(size_t)m * N + row0 + r] = static_cast<half>(v);
      }
    }
  }
"""

_ROTATE_SOURCE = """
  constexpr int B = 1024;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const int K = x_shape[x_ndim - 1];
  const size_t base = (size_t)threadgroup_position_in_grid.x * B;
  const int col0 = (int)(base % (size_t)K);
  const int e0 = (int)tid * 8;
  float v[8];
  for (int p = 0; p < 8; ++p) {
    float e = float(x[base + e0 + p]);
    v[p] = e * signs[col0 + e0 + p];
  }
  for (int h = 1; h < 8; h <<= 1) {
    for (int p = 0; p < 8; ++p) {
      if ((p & h) == 0) {
        float a = v[p];
        float b = v[p + h];
        v[p] = a + b;
        v[p + h] = a - b;
      }
    }
  }
  for (uint m = 1; m < 32; m <<= 1) {
    const bool upper = (lane & m) != 0;
    for (int p = 0; p < 8; ++p) {
      float o = simd_shuffle_xor(v[p], (ushort)m);
      v[p] = upper ? (o - v[p]) : (v[p] + o);
    }
  }
  threadgroup float tg[B];
  for (int p = 0; p < 8; ++p) {
    tg[e0 + p] = v[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 0.03125f;
  for (int g = (int)tid; g < 256; g += 128) {
    float w0 = tg[g];
    float w1 = tg[g + 256];
    float w2 = tg[g + 512];
    float w3 = tg[g + 768];
    float a0 = w0 + w1;
    float a1 = w0 - w1;
    float a2 = w2 + w3;
    float a3 = w2 - w3;
    float r[4];
    r[0] = a0 + a2;
    r[2] = a0 - a2;
    r[1] = a1 + a3;
    r[3] = a1 - a3;
    for (int q = 0; q < 4; ++q) {
      const int e = g + 256 * q;
      y[base + e] = static_cast<T>(r[q] * scale);
    }
  }
"""


@functools.cache
def _ternary_kernel():
    return mx.fast.metal_kernel(
        name="omlx_prism_ternary_qmv",
        input_names=["x", "w", "scales"],
        output_names=["y"],
        header=_TERNARY_HEADER,
        source=_TERNARY_SOURCE,
    )


@functools.cache
def _rotate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_prism_hadamard_rotate",
        input_names=["x", "signs"],
        output_names=["y"],
        source=_ROTATE_SOURCE,
    )


def ternary_qmv(x, weight, scales):
    """``x @ W.T`` for 1..``MAX_ROWS`` float16 rows of a ternary matrix."""
    rows, outputs = x.size // x.shape[-1], weight.shape[0]
    return _ternary_kernel()(
        inputs=[x.reshape(rows, -1), weight, scales],
        template=[("M", rows), ("R", _ROWS), ("SG", _SIMDGROUPS)],
        grid=(32 * _SIMDGROUPS, outputs // (_ROWS * _SIMDGROUPS), 1),
        threadgroup=(32 * _SIMDGROUPS, 1, 1),
        output_shapes=[(*x.shape[:-1], outputs)],
        output_dtypes=[mx.float16],
    )[0]


def rotate(x, signs):
    """``H(signs * x)`` over blocks of 1024, computed in float32."""
    return _rotate_kernel()(
        inputs=[x, signs],
        template=[("T", x.dtype)],
        grid=(128 * (x.size // _BLOCK), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


class _SharedRotation:
    """One rotation per activation for ``fanout`` sibling projections.

    The entry holds the activation itself, so its identity cannot be reused
    while the entry lives; it is dropped once every sibling has read it."""

    def __init__(self, fanout: int):
        self.fanout = fanout
        self.entry = None

    def __call__(self, x, signs):
        if self.entry is not None and self.entry[0] is x:
            _, rotated, left = self.entry
        else:
            rotated, left = rotate(x, signs), self.fanout
        self.entry = (x, rotated, left - 1) if left > 1 else None
        return rotated


@functools.cache
def _fast_linear_class(base):
    class FastHadamardQuantizedLinear(base):
        def __call__(self, x):
            if x.dtype != mx.float16 or not x.size:
                return super().__call__(x)
            x = self._rotation(x, self.signs)
            if self._ternary and x.size <= MAX_ROWS * x.shape[-1]:
                return ternary_qmv(x, self.weight, self.scales)
            return mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )

    return FastHadamardQuantizedLinear


def _kernels_match(linear, base) -> bool:
    """Both kernels agree with the stock path of ``linear`` on this GPU."""
    width = linear.signs.shape[0]
    x = mx.random.normal((MAX_ROWS, width), key=mx.random.key(0)).astype(mx.float16)
    y = mx.hadamard_transform(
        (x.astype(mx.float32) * linear.signs).reshape(-1, _BLOCK), scale=_BLOCK**-0.5
    )
    if not mx.array_equal(rotate(x, linear.signs), y.reshape(x.shape).astype(x.dtype)):
        return False
    want = base.__call__(linear, x).astype(mx.float32)
    got = ternary_qmv(rotate(x, linear.signs), linear.weight, linear.scales)
    return bool(mx.allclose(got.astype(mx.float32), want, rtol=5e-3, atol=5e-3).item())


def apply_prism_hadamard_fast_path(model) -> int:
    """Move the packed projections of a loaded Prism model to the fast kernels.

    Returns the number of projections moved; 0 leaves the model as loaded."""
    if getattr(getattr(model, "config", None), "model_type", None) != (
        "prism_hadamard_qwen35"
    ):
        return 0
    language_model = getattr(model, "language_model", None)
    if language_model is None or not mx.metal.is_available():
        return 0
    from mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35 import (
        HadamardQuantizedLinear as Base,
    )

    modules = dict(language_model.named_modules())
    linears = {
        path: module
        for path, module in modules.items()
        if type(module) is Base and module.block == _BLOCK
    }
    ternary = {
        path: mx.array_equal(module.biases, -module.scales)
        for path, module in linears.items()
        if module.weight.shape[0] >= _MIN_OUTPUTS
        and module.weight.shape[0] % (_ROWS * _SIMDGROUPS) == 0
        and module.signs.shape[0] % 512 == 0
        and module.scales.dtype == mx.float16
    }
    mx.eval(ternary)
    probe = next((path for path, ok in ternary.items() if ok.item()), None)
    if probe is None or not _kernels_match(linears[probe], Base):
        logger.warning("Prism Hadamard kernels do not match MLX here; not used")
        return 0
    fast = _fast_linear_class(Base)
    for path, module in linears.items():
        module._rotation = _SharedRotation(1)
        module._ternary = path in ternary and bool(ternary[path].item())
        module.__class__ = fast
    for path in modules:
        for names in _SIBLINGS:
            group = [linears.get(f"{path}.{name}") for name in names]
            if all(group) and all(
                mx.array_equal(m.signs, group[0].signs).item() for m in group[1:]
            ):
                shared = _SharedRotation(len(group))
                for module in group:
                    module._rotation = shared
    logger.info("Prism Hadamard fast projections: %d", len(linears))
    return len(linears)
