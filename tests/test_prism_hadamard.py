# SPDX-License-Identifier: Apache-2.0
"""Fast Prism Hadamard projections against mlx-vlm's."""

import types

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35 import (
    HadamardQuantizedLinear,
)

from omlx.patches import prism_hadamard as fast

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _linear(outputs, width, signs, ternary=True):
    linear = HadamardQuantizedLinear(width, outputs, 1024)
    codes = mx.random.randint(0, 3, (outputs, width // 16, 16)).astype(mx.uint32)
    linear.weight = mx.sum(codes << (2 * mx.arange(16, dtype=mx.uint32)), axis=-1)
    linear.scales = mx.random.uniform(0.01, 0.03, linear.scales.shape).astype(mx.float16)
    linear.biases = -linear.scales if ternary else -1.5 * linear.scales
    linear.signs = signs
    return linear


def _model(ternary=True):
    mx.random.seed(0)
    signs = mx.where(mx.random.uniform(shape=(5120,)) > 0.5, 1.0, -1.0)
    model = nn.Module()
    model.config = types.SimpleNamespace(model_type="prism_hadamard_qwen35")
    model.language_model = nn.Module()
    mlp = model.language_model.mlp = nn.Module()
    mlp.gate_proj = _linear(2048, 5120, signs, ternary)
    mlp.up_proj = _linear(2048, 5120, signs, ternary)
    mlp.k_proj = _linear(1024, 5120, signs, ternary)
    mx.eval(model.parameters())
    return model, mlp


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 64])
def test_projections_match_stock_and_rows_match_single_rows(rows):
    model, mlp = _model()
    x = mx.random.normal((1, rows, 5120)).astype(mx.float16)
    names = ("gate_proj", "up_proj", "k_proj")
    want = [mlp[name](x) for name in names]
    mx.eval(want)
    assert fast.apply_prism_hadamard_fast_path(model) == 3
    got = [mlp[name](x) for name in names]
    for a, b in zip(want, got):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.allclose(a, b, rtol=5e-3, atol=5e-3).item()
    if rows <= fast.MAX_ROWS:
        single = mx.concatenate([mlp.gate_proj(x[:, r : r + 1]) for r in range(rows)], 1)
        assert mx.array_equal(single, got[0]).item()


def test_siblings_share_one_rotation(monkeypatch):
    model, mlp = _model()
    fast.apply_prism_hadamard_fast_path(model)
    calls = []
    rotate = fast.rotate
    monkeypatch.setattr(fast, "rotate", lambda *a: calls.append(1) or rotate(*a))
    for _ in range(2):
        x = mx.random.normal((1, 2, 5120)).astype(mx.float16)
        mx.eval(mlp.gate_proj(x), mlp.up_proj(x))
    assert len(calls) == 2
    assert mlp.gate_proj._rotation.entry is None


def test_a_pack_that_is_not_ternary_keeps_the_stock_projections():
    model, mlp = _model(ternary=False)
    assert fast.apply_prism_hadamard_fast_path(model) == 0
    assert type(mlp.gate_proj) is HadamardQuantizedLinear
