# SPDX-License-Identifier: Apache-2.0
"""Fast Prism Hadamard projections against mlx-vlm's."""

import json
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


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 16])
def test_projections_match_stock_and_rows_match_single_rows(rows, monkeypatch):
    monkeypatch.setenv("OMLX_PRISM_BITS", "0")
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


def _relative_error(got, want):
    got, want = got.astype(mx.float32), want.astype(mx.float32)
    return (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item()


@pytest.mark.parametrize("rows", [24, 31, 32, 40, 64, 128, 130, 200, 256])
def test_paired_rows_stay_within_the_rounding_error(rows):
    model, mlp = _model()
    x = mx.random.normal((1, rows, 5120)).astype(mx.float16)
    want = mlp.gate_proj(x)
    mx.eval(want)
    fast.apply_prism_hadamard_fast_path(model)
    assert mlp.gate_proj._pairs
    got = mlp.gate_proj(x)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert _relative_error(got, want) < 0.02


def test_paired_fields_never_touch_in_the_worst_case():
    """Every partial sum at its bound: all weights +1, all activations equal."""
    weight = mx.full((32, 320), 0xAAAAAAAA, dtype=mx.uint32)
    scales = mx.ones((32, 40), dtype=mx.float16) * 0.001
    sign = mx.where(mx.arange(128) % 2 == 0, 1.0, -1.0)[:, None]
    x = (sign * mx.ones((128, 5120))).astype(mx.float16)
    got = fast.ternary_qmm_pairs(x, weight, scales)
    want = sign * 5120 * scales[0, 0].item()
    assert mx.allclose(got.astype(mx.float32), mx.broadcast_to(want, got.shape), rtol=2e-2).item()


def test_a_row_does_not_depend_on_its_partner():
    model, mlp = _model()
    fast.apply_prism_hadamard_fast_path(model)
    linear = mlp.gate_proj
    x = mx.random.normal((128, 5120)).astype(mx.float16)
    y = mx.concatenate([x[:1], mx.zeros((127, 5120), dtype=mx.float16)])
    a = fast.ternary_qmm_pairs(x, linear.weight, linear.scales)[0]
    b = fast.ternary_qmm_pairs(y, linear.weight, linear.scales)[0]
    assert mx.array_equal(a, b).item()


def test_pairs_can_be_disabled(monkeypatch):
    monkeypatch.setenv("OMLX_PRISM_PAIRS", "0")
    model, mlp = _model()
    fast.apply_prism_hadamard_fast_path(model)
    assert not mlp.gate_proj._pairs


@pytest.mark.parametrize("rows", range(1, fast.BIT_ROWS + 1))
def test_bit_planes_stay_within_the_rounding_error(rows):
    model, mlp = _model()
    x = mx.random.normal((1, rows, 5120)).astype(mx.float16)
    want = mlp.gate_proj(x)
    mx.eval(want)
    fast.apply_prism_hadamard_fast_path(model)
    assert mlp.gate_proj._bits and not mlp.k_proj._bits
    got = mlp.gate_proj(x)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert _relative_error(got, want) < 0.02
    single = mx.concatenate([mlp.gate_proj(x[:, r : r + 1]) for r in range(rows)], 1)
    assert mx.array_equal(single, got).item()


def test_bit_weights_hold_every_code():
    """Each one-hot activation reads one column back, for all 243 five-row codes."""
    digits = mx.arange(243)[None] // mx.array([1, 3, 9, 27, 81])[:, None] % 3
    codes = mx.zeros((5, 256), dtype=mx.uint32)
    codes[:, :243] = digits.astype(mx.uint32)
    weight = mx.sum(codes.reshape(5, 16, 16) << (2 * mx.arange(16, dtype=mx.uint32)), -1)
    scales = mx.ones((5, 2), dtype=mx.float16)
    bits = fast.bit_weights(weight, scales)
    eye = mx.eye(256, dtype=mx.float16)
    got = mx.concatenate([fast.ternary_qmm_bits(eye[c : c + 4], bits, 5) for c in range(0, 256, 4)])
    assert mx.allclose(got, codes.T.astype(mx.float16) - 1, atol=1e-3).item()


def test_bit_planes_can_be_disabled(monkeypatch):
    monkeypatch.setenv("OMLX_PRISM_BITS", "0")
    model, mlp = _model()
    fast.apply_prism_hadamard_fast_path(model)
    assert not mlp.gate_proj._bits


def test_a_failure_while_packing_the_weights_leaves_a_working_model(monkeypatch):
    model, mlp = _model()
    x = mx.random.normal((1, 2, 5120)).astype(mx.float16)
    want = [mlp.gate_proj(x), mlp.up_proj(x)]
    mx.eval(want)
    pack, calls = fast.bit_weights, []

    def fail_on_the_second_matrix(*args):
        calls.append(1)
        if len(calls) == 3:  # the first call is the probe's
            raise RuntimeError("out of memory")
        return pack(*args)

    monkeypatch.setattr(fast, "bit_weights", fail_on_the_second_matrix)
    with pytest.raises(RuntimeError, match="out of memory"):
        fast.apply_prism_hadamard_fast_path(model)
    for projection, expected in zip((mlp.gate_proj, mlp.up_proj), want):
        assert _relative_error(projection(x), expected) < 0.02


@pytest.mark.parametrize(
    "model_type, listed, enabled, loaded",
    [
        ("prism_hadamard_qwen35", False, True, True),
        ("prism_hadamard_qwen35", False, False, False),
        ("prism_hadamard_qwen35", True, True, False),
        ("qwen3_5", False, True, False),
    ],
)
def test_the_head_missing_from_the_index_is_loaded_once(
    tmp_path, model_type, listed, enabled, loaded
):
    from mlx_vlm import utils

    from omlx.engine.vlm import _load_unlisted_mtp_on_load
    from omlx.utils.model_loading import _checkpoint_has_mtp_weights

    shards = {"language_model.a": "model.safetensors"}
    if listed:
        shards["mtp.b"] = "mtp.safetensors"
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"language_model.a": mx.ones(1)})
    mx.save_safetensors(str(tmp_path / "mtp.safetensors"), {"mtp.b": mx.ones(1)})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": shards})
    )
    assert _checkpoint_has_mtp_weights(tmp_path) == (loaded or listed or not enabled)

    original = utils._load_safetensors
    settings = types.SimpleNamespace(mtp_enabled=enabled)
    with _load_unlisted_mtp_on_load(tmp_path, settings):
        first = utils._load_safetensors(str(tmp_path / "model.safetensors"))
        second = utils._load_safetensors(str(tmp_path / "model.safetensors"))
    assert ("mtp.b" in first) == loaded
    assert "mtp.b" not in second
    assert utils._load_safetensors is original
