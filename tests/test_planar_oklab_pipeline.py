"""Tests for plateau Oklab unmixing, planar graph topology, and 3-layer G1 smoothing."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from kurva_core.export.svg_planar_exporter import SvgExportConfig, export_planar_svg
from kurva_core.inference.neural_boundary_refiner import run_planar_neural_refinement
from kurva_core.inference.oklab_quantizer import quantize_oklab_regions
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.topology.curve_smoother import smooth_planar_graph
from kurva_core.topology.planar_graph import build_planar_graph
from kurva_eval.real_image_eval import rasterize_svg_resvg


def _make_mock_provider() -> OnnxHybridProvider:
    def _runner(inputs: np.ndarray) -> np.ndarray:
        b, _, h, w = inputs.shape
        out = np.zeros((b, 11, h, w), dtype=np.float32)
        out[:, 5, :, :] = 0.1
        return out

    return OnnxHybridProvider(
        manifest={"feature_schema_version": "3.1.0", "num_channels": 11},
        runner=_runner,
    )


def _make_noisy_nested_logo() -> np.ndarray:
    """Create 128x128 2-tone nested logo with anti-aliased gray edges and noise."""
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    outer_r = np.hypot(xx - 64.0, yy - 64.0)
    # Smooth anti-aliased rings: black bg -> white ring -> black ring -> white center
    mask = np.zeros((h, w), dtype=np.float32)
    mask += np.clip(48.5 - outer_r, 0.0, 1.0)
    mask -= np.clip(30.5 - outer_r, 0.0, 1.0)
    mask += np.clip(14.5 - outer_r, 0.0, 1.0)
    mask = np.clip(mask, 0.0, 1.0)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 4.0, size=(h, w))
    gray = np.clip(mask * 255.0 + noise, 0.0, 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _make_gradient_portrait(size: int = 128) -> np.ndarray:
    """Create a smooth studio-lit portrait with near-identical green background tones."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((size, size, 3), dtype=np.float32)
    # Subtle studio green background gradient (Delta-E < 0.035 across background)
    img[..., 0] = 48.0 + 4.0 * (yy / size)
    img[..., 1] = 148.0 + 6.0 * (xx / size)
    img[..., 2] = 28.0 + 3.0 * (yy / size)

    head_mask = ((xx - 64.0) ** 2 + (yy - 58.0) ** 2) <= 36.0 ** 2
    r_norm = np.hypot(xx - 64.0, yy - 58.0) / 36.0
    skin_shade = 0.5 + 0.3 * ((xx - 64.0) / 36.0) - 0.25 * r_norm
    img[head_mask, 0] = 170.0 + 65.0 * skin_shade[head_mask]
    img[head_mask, 1] = 110.0 + 55.0 * skin_shade[head_mask]
    img[head_mask, 2] = 80.0 + 45.0 * skin_shade[head_mask]

    shirt_mask = yy > 92.0
    shirt_fold = 0.5 + 0.5 * np.sin((xx - 64.0) * 0.25) * np.cos((yy - 92.0) * 0.15)
    img[shirt_mask, 0] = 205.0 + 40.0 * shirt_fold[shirt_mask]
    img[shirt_mask, 1] = 210.0 + 38.0 * shirt_fold[shirt_mask]
    img[shirt_mask, 2] = 220.0 + 32.0 * shirt_fold[shirt_mask]

    cap_mask = head_mask & (yy < 40.0)
    img[cap_mask] = np.array([236.0, 236.0, 240.0], dtype=np.float32)
    rng = np.random.default_rng(11)
    img += rng.normal(0.0, 2.5, size=(size, size, 3)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_nested_hole_logo_with_aa_and_noise() -> None:
    """AA + noisy 2-color nested logo locks to 2 pure colors and preserves all holes."""
    img = _make_noisy_nested_logo()
    q_res = quantize_oklab_regions(img, max_colors=2, min_area_px=8)
    assert q_res.palette_srgb.shape[0] == 2
    assert np.all((q_res.alpha_field >= 0.0) & (q_res.alpha_field <= 0.5))

    res = run_planar_neural_refinement(
        img,
        rasterize_svg_resvg,
        provider=_make_mock_provider(),
        max_colors=2,
        min_area_px=8,
        max_iters=1,
    )
    assert len(res.graph.faces) >= 4
    assert any(len(f.hole_rings) >= 1 for f in res.graph.faces)
    assert res.mean_delta_e_history[-1] < 0.04


def test_gradient_portrait_merges_and_refines() -> None:
    """Smooth portrait merges near-identical background tones and refines Delta-E."""
    img = _make_gradient_portrait(128)
    q_res = quantize_oklab_regions(img, max_colors=0, min_area_px=8)
    assert q_res.mode == "photo"
    assert q_res.palette_srgb.shape[0] <= 32

    res = run_planar_neural_refinement(
        img,
        rasterize_svg_resvg,
        provider=_make_mock_provider(),
        max_iters=2,
        budget_ms=5000.0,
    )
    assert len(res.graph.faces) >= 4
    assert res.mean_delta_e_history[-1] <= res.mean_delta_e_history[0]
    assert res.mean_delta_e_history[-1] < 0.03


def test_svg_export_micro_stroke_toggle() -> None:
    """--micro-stroke 0.35 and --no-stroke emit identical path d coordinates."""
    img = _make_noisy_nested_logo()
    q_res = quantize_oklab_regions(img, max_colors=2, min_area_px=8)
    graph = build_planar_graph(q_res.label_map, q_res.palette_srgb)
    smooth_planar_graph(graph, alpha_field=q_res.alpha_field)

    svg_on = export_planar_svg(graph, SvgExportConfig(micro_stroke_width=0.35))
    svg_off = export_planar_svg(graph, SvgExportConfig(micro_stroke_width=0.0))

    d_on = re.findall(r'\sd="([^"]+)"', svg_on)
    d_off = re.findall(r'\sd="([^"]+)"', svg_off)
    assert len(d_on) > 0
    assert d_on == d_off
    assert 'stroke-width="0.35"' in svg_on
    assert 'stroke="none"' in svg_off


def test_real_weights_planar_smoke() -> None:
    """Smoke test planar Oklab pipeline with real ONNX weights when present."""
    weights = Path("models/kurva_v3/backbone_fp32.onnx")
    if not weights.exists():
        pytest.skip("Real ONNX weights not present")
    img = _make_noisy_nested_logo()
    res = run_planar_neural_refinement(
        img,
        rasterize_svg_resvg,
        provider=OnnxHybridProvider(model_path=weights),
        max_colors=2,
        max_iters=1,
    )
    assert res.mean_delta_e_history[-1] < 0.05
    assert 'fill-rule="evenodd"' in res.svg
