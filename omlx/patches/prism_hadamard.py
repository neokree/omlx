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

* ``PAIR_ROWS`` or more rows (prefill) take a product that packs two tokens into
  one float32, so one multiply-add does the work of two. Activations are rounded
  to integers per token and per 128 columns; with weights in {-1, 0, 1} the L1
  norm of 64 columns bounds every partial sum, the scale keeps that bound within
  11 bits and the two fields can never touch. The rounding is the only error
  (0.8% of the output norm on Gaussian data). ``OMLX_PRISM_PAIRS=0`` disables it.

Everything else keeps the stock product.
"""

from __future__ import annotations

import functools
import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

MAX_ROWS = 4
# Rows in one threadgroup of the paired product; shorter tails above half of it
# are padded with zeros, the rest stay on the stock kernel.
PAIR_ROWS = 128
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


# Token pairs p = a * 4096 + b and one scale per token and 128 columns.
_PAIR_PACK_SOURCE = """
    const uint K=x_shape[1], g=thread_position_in_grid.x, t=thread_position_in_grid.y*2;
    const device half* a=x+t*K+g*128; const device half* b=a+K; float ma=0,mb=0;
    for(uint r=0;r<128;r+=64){ float sa=0,sb=0; for(uint i=0;i<64;i++){sa+=abs(float(a[r+i]));sb+=abs(float(b[r+i]));} ma=max(ma,sa);mb=max(mb,sb); }
    const float B=2047.0f-32, qa=ma>0?B/ma:0, qb=mb>0?B/mb:0;
    for(uint i=0;i<128;i++) p[(t/2)*K+g*128+i]=rint(float(a[i])*qa)*4096.0f+rint(float(b[i])*qb);
    s[t*(K/128)+g]=ma/B; s[(t+1)*(K/128)+g]=mb/B;
"""

# One threadgroup: 32 output rows by 64 pairs, four simdgroups of 2x4 8x8 blocks.
# More blocks, or loops left rolled, spill registers and lose the gain.
_PAIR_HEADER = """
#include <metal_simdgroup_matrix>
#define SM 4
#define SN 1
#define FM 2
#define FN 4
#define KC 32
"""
_PAIR_SOURCE = """
    const uint K=p_shape[1], N=w_shape[0], G=K/128, sg=simdgroup_index_in_threadgroup, ln=thread_index_in_simdgroup, th=thread_index_in_threadgroup;
    const uint ER=((ln>>2)&4)+((ln>>1)&3), EC=((ln>>2)&2)*2+(ln&1)*2;
    constexpr uint BM=SM*FM*8, BN=SN*FN*8, TH=SM*SN*32, NW=BN*KC/8;
    const uint n0=threadgroup_position_in_grid.x*BN, m0=threadgroup_position_in_grid.y*BM;
    const uint sn=(sg%SN)*FN*8, sm=(sg/SN)*FM*8;
    #define U _Pragma("clang loop unroll(full)")
    #define ALL U for(uint i=0;i<FM;i++) U for(uint j=0;j<FN;j++)
    threadgroup float W[KC*BN];
    float4 Fm[FM][FN];
    simdgroup_float8x8 A[FM][FN]; float2 LO[FM][FN];
    ALL{A[i][j]=simdgroup_float8x8(0.0f);Fm[i][j]=0;}
    #define EL(i,j) reinterpret_cast<thread float2&>(A[i][j].thread_elements())
    const device float* P=p+(m0+sm)*K; const device uint* w0=w+n0*(K/16);
    for(uint g=0;g<G;g++){
        for(uint hf=0;hf<2;hf++){
            for(uint c0=0;c0<64;c0+=KC){
                const uint c=g*128+hf*64+c0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                U for(uint z=0;z<(NW+TH-1)/TH;z++){ const uint u=th+z*TH; if(u<NW){ const uint r=u/(KC/8), q=u%(KC/8); const uint v=w0[r*(K/16)+c/16+(q>>1)]>>((q&1)*16); U for(uint i=0;i<8;i++) W[(q*8+i)*BN+r]=float((v>>(2*i))&3u)-1.0f; } }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint k=0;k<KC;k+=8){
                    simdgroup_float8x8 X[FM],Y[FN];
                    U for(uint i=0;i<FM;i++) simdgroup_load(X[i],P+i*8*K+c+k,K);
                    U for(uint j=0;j<FN;j++) simdgroup_load(Y[j],W+k*BN+sn+j*8,BN);
                    ALL simdgroup_multiply_accumulate(A[i][j],X[i],Y[j],A[i][j]);
                }
            }
            if(hf==0) ALL{ const float2 e=EL(i,j), h=rint(e*(1.0f/4096.0f))*4096.0f; LO[i][j]=e-h; EL(i,j)=h; }
        }
        ALL{ const uint row=n0+sn+j*8+EC, tk=(m0+sm+i*8+ER)*2; const float2 ws=float2(scales[row*G+g],scales[(row+1)*G+g]);
             const float2 e=EL(i,j), h=rint(e*(1.0f/4096.0f)), l=fma(h,-4096.0f,e)+LO[i][j];
             Fm[i][j]+=float4(h*ws*s[tk*G+g],l*ws*s[(tk+1)*G+g]); A[i][j]=simdgroup_float8x8(0.0f); }
    }
    ALL{ const uint row=n0+sn+j*8+EC, tk=(m0+sm+i*8+ER)*2; const half4 f=half4(Fm[i][j]); y[tk*N+row]=f.x; y[tk*N+row+1]=f.y; y[(tk+1)*N+row]=f.z; y[(tk+1)*N+row+1]=f.w; }
"""


@functools.cache
def _pair_kernels():
    return (
        mx.fast.metal_kernel(
            name="omlx_prism_pair_pack",
            input_names=["x"],
            output_names=["p", "s"],
            source=_PAIR_PACK_SOURCE,
        ),
        mx.fast.metal_kernel(
            name="omlx_prism_pair_qmm",
            input_names=["p", "s", "w", "scales"],
            output_names=["y"],
            header=_PAIR_HEADER,
            source=_PAIR_SOURCE,
        ),
    )


def ternary_qmm_pairs(x, weight, scales):
    """``x @ W.T`` for a multiple of ``PAIR_ROWS`` float16 rows, two per float32."""
    width, outputs = x.shape[-1], weight.shape[0]
    rows = x.size // width
    pack, multiply = _pair_kernels()
    pairs, steps = pack(
        inputs=[x.reshape(rows, width)],
        grid=(width // 128, rows // 2, 1),
        threadgroup=(8, 8, 1),
        output_shapes=[(rows // 2, width), (rows, width // 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return multiply(
        inputs=[pairs, steps, weight, scales],
        grid=(128 * (outputs // 32), rows // PAIR_ROWS, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*x.shape[:-1], outputs)],
        output_dtypes=[mx.float16],
    )[0]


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
            if self._pairs and x.ndim == 3 and x.shape[0] == 1:
                rows = x.shape[1]
                tail = rows % PAIR_ROWS
                if tail > PAIR_ROWS // 2:
                    padded = mx.pad(x, [(0, 0), (0, PAIR_ROWS - tail), (0, 0)])
                    return ternary_qmm_pairs(padded, self.weight, self.scales)[:, :rows]
                if rows >= PAIR_ROWS:
                    head = ternary_qmm_pairs(
                        x[:, : rows - tail], self.weight, self.scales
                    )
                    if not tail:
                        return head
                    return mx.concatenate([head, self._stock(x[:, rows - tail :])], 1)
            return self._stock(x)

        def _stock(self, x):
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


def _pairs_match(linear) -> bool:
    """The paired product stays within its rounding error on this GPU."""
    width = linear.signs.shape[0]
    x = mx.random.normal((PAIR_ROWS, width), key=mx.random.key(1)).astype(mx.float16)
    want = linear._stock(x).astype(mx.float32)
    got = ternary_qmm_pairs(x, linear.weight, linear.scales).astype(mx.float32)
    return bool((mx.linalg.norm(got - want) < 0.02 * mx.linalg.norm(want)).item())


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
    pairs = os.environ.get("OMLX_PRISM_PAIRS", "1") != "0" and _pairs_match(
        linears[probe]
    )
    for module in linears.values():
        module._pairs = pairs and module._ternary and module.weight.shape[0] % 32 == 0
    for path in modules:
        for names in _SIBLINGS:
            group = [linears.get(f"{path}.{name}") for name in names]
            if all(group) and all(
                mx.array_equal(m.signs, group[0].signs).item() for m in group[1:]
            ):
                shared = _SharedRotation(len(group))
                for module in group:
                    module._rotation = shared
    logger.info("Prism Hadamard fast projections: %d, pairs: %s", len(linears), pairs)
    return len(linears)
