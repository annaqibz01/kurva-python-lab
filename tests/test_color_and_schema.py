"""Tests for 11-channel schema, dual color space, signal estimators, and eval."""

from __future__ import annotations

import numpy as np
import pytest

from kurva_core.color.signal import (
    compute_active_tile_mask,
    estimate_blend_gamma,
    estimate_edge_blur,
    estimate_noise_sigma,
    recover_subpixel_stroke,
)
from kurva_core.color.spaces import (
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_rgb,
    preprocess_dual_space,
    srgb_to_linear,
)
from kurva_core.fields.schema import (
    CHANNEL_NAMES,
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    FieldTensorSpec,
    SchemaMismatchError,
)
from kurva_eval.metrics import (
    compute_ciede2000_mean,
    count_svg_primitives_and_params,
    evaluate_svg_pair,
    rasterize_svg_resvg,
)


def test_field_tensor_spec_validation() -> None:
    """Verify FieldTensorSpec accepts valid (H, W, 11) fp16 and rejects mismatches."""
    assert FEATURE_SCHEMA_VERSION == "3.1.0"
    assert FIELD_NUM_CHANNELS == 11
    assert len(CHANNEL_NAMES) == 11

    spec = FieldTensorSpec(height=16, width=24)
    valid = np.zeros((16, 24, 11), dtype=FIELD_DTYPE)
    spec.validate(valid)

    with pytest.raises(SchemaMismatchError):
        spec.validate(np.zeros((16, 24, 10), dtype=FIELD_DTYPE))
    with pytest.raises(SchemaMismatchError):
        spec.validate(np.zeros((16, 24, 11), dtype=np.float32))
    with pytest.raises(SchemaMismatchError):
        FieldTensorSpec(height=16, width=24, schema_version="3.0.0").validate(valid)


def test_linear_rgb_oklab_roundtrip() -> None:
    """Verify Linear-RGB <-> Oklab roundtrip error is below 1e-6."""
    rng = np.random.default_rng(42)
    lin = rng.uniform(0.01, 0.99, size=(32, 32, 3)).astype(np.float64)
    oklab = linear_rgb_to_oklab(lin, dtype=np.float64)
    reconstructed = oklab_to_linear_rgb(oklab, dtype=np.float64)
    assert np.max(np.abs(lin - reconstructed)) < 1e-6

    srgb_u8 = np.rint(linear_to_srgb(lin) * 255.0).astype(np.uint8)
    dual = preprocess_dual_space(srgb_u8)
    assert dual.linear_rgb.dtype == np.float32
    assert dual.oklab.dtype == np.float32


def _make_synthetic_step_edge(blend_gamma: float) -> np.ndarray:
    """Build a synthetic 32x32 vertical step edge blended in gamma space."""
    fg_srgb = np.array([0.95, 0.2, 0.1], dtype=np.float64)
    bg_srgb = np.array([0.1, 0.4, 0.9], dtype=np.float64)
    fg_g = np.power(fg_srgb, blend_gamma)
    bg_g = np.power(bg_srgb, blend_gamma)

    img = np.zeros((32, 32, 3), dtype=np.float64)
    img[:, :15] = fg_srgb
    img[:, 17:] = bg_srgb
    for col, alpha in ((15, 0.75), (16, 0.25)):
        blended = alpha * fg_g + (1.0 - alpha) * bg_g
        img[:, col] = np.power(blended, 1.0 / blend_gamma)
    return img


def test_blend_gamma_recovery() -> None:
    """Verify automatic blend gamma recovery on linear (1.0) vs sRGB (2.2) edges."""
    g_linear = estimate_blend_gamma(_make_synthetic_step_edge(1.0))
    g_srgb = estimate_blend_gamma(_make_synthetic_step_edge(2.2))
    assert g_linear < 1.35
    assert g_srgb > 1.85


def test_subpixel_stroke_recovery() -> None:
    """Verify exact width and sub-pixel centroid recovery for 0.6 px and 1.0 px strokes."""
    w06, x06 = recover_subpixel_stroke(np.array([0.0, 0.3, 0.3]))
    assert w06 == pytest.approx(0.6, abs=1e-6)
    assert x06 == pytest.approx(0.5, abs=1e-6)

    w10, x10 = recover_subpixel_stroke(np.array([0.0, 0.5, 0.5]))
    assert w10 == pytest.approx(1.0, abs=1e-6)
    assert x10 == pytest.approx(0.5, abs=1e-6)


def test_noise_blur_and_active_tiles() -> None:
    """Verify Immerkaer noise, edge blur, and active tile mask behavior."""
    rng = np.random.default_rng(7)
    sigma_true = 0.03
    noisy = rng.normal(0.5, sigma_true, size=(128, 128))
    sigma_est = estimate_noise_sigma(noisy)
    assert sigma_est == pytest.approx(sigma_true, abs=0.005)

    edge_img = np.zeros((64, 64, 3), dtype=np.float32)
    edge_img[:, 32:] = 1.0
    assert estimate_edge_blur(srgb_to_linear(edge_img)) >= 0.0

    sparse = np.zeros((256, 512, 3), dtype=np.float32)
    sparse[:, 128:132] = 1.0
    mask = compute_active_tile_mask(sparse, tile_size=256, stride=224)
    assert mask.shape == (1, 3)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, 2]) is False


def test_resvg_and_ciede2000_eval() -> None:
    """Verify resvg rasterization, CIEDE2000 self-zero, and primitive counting."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
        '<rect x="0" y="0" width="32" height="32" fill="#ffffff"/>'
        '<path d="M 4 4 L 28 28 Z" stroke="#000000" stroke-width="2"/>'
        '<circle cx="16" cy="16" r="6" fill="#ff0000"/>'
        "</svg>"
    )
    raster = rasterize_svg_resvg(svg, width=32, height=32)
    assert raster.shape == (32, 32, 3)
    assert compute_ciede2000_mean(raster, raster) == pytest.approx(0.0, abs=1e-9)

    counts = count_svg_primitives_and_params(svg)
    assert counts["total_primitives"] == 3
    assert counts["path_count"] == 1
    assert counts["shape_count"] == 2
    assert counts["path_commands"] == 3

    pair = evaluate_svg_pair(raster, svg)
    assert pair["ciede2000_mean"] == pytest.approx(0.0, abs=1e-9)
