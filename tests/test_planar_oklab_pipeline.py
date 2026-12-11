"""Unit and regression tests for deterministic Oklab planar graph + ONNX refinement."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from kurva_core.export.svg_planar_exporter import SvgExportConfig, export_planar_svg
from kurva_core.inference.neural_boundary_refiner import run_planar_neural_refinement
from kurva_core.inference.oklab_quantizer import quantize_oklab_regions
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.topology.planar_graph import build_planar_graph
from kurva_eval.real_image_eval import rasterize_svg_resvg


class _MockRunner:
    """Deterministic (N, 11, H, W) mock ONNX runner."""

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        n, _, h, w = batch.shape
        out = np.zeros((n, 11, h, w), dtype=np.float32)
        out[:, 1, :, :] = 1.0
        return out


def _make_mock_provider() -> OnnxHybridProvider:
    return OnnxHybridProvider(
        manifest={"feature_schema_version": "3.1.0", "num_channels": 11},
        runner=_MockRunner(),
    )


def _make_nested_logo(size: int = 128) -> np.ndarray:
    """Black bg -> white outer island -> black letter ring -> white inner counter."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[16:112, 16:112] = 255
    img[32:96, 32:96] = 0
    img[48:80, 48:80] = 255
    return img


def _make_gradient_portrait(size: int = 128) -> np.ndarray:
    """Smooth continuous-tone gradient with a soft shaded oval."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = 60.0 + 90.0 * (yy / size)
    g = 110.0 + 70.0 * (xx / size)
    b = 80.0 + 60.0 * (1.0 - yy / size)
    img = np.stack([r, g, b], axis=-1)
    dist = ((xx - size * 0.5) / (size * 0.25)) ** 2 + ((yy - size * 0.5) / (size * 0.32)) ** 2
    inside = dist < 1.0
    shade = np.clip(1.0 - dist, 0.0, 1.0)
    img[inside, 0] = 175.0 + 55.0 * shade[inside]
    img[inside, 1] = 125.0 + 45.0 * shade[inside]
    img[inside, 2] = 95.0 + 35.0 * shade[inside]
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def test_nested_hole_logo_reconstruction() -> None:
    """Nested logo rings must all reconstruct with low Oklab Delta-E."""
    logo = _make_nested_logo(128)
    res = run_planar_neural_refinement(
        logo,
        rasterize_svg_resvg,
        provider=_make_mock_provider(),
        max_iters=1,
    )
    assert res.mode == "flat_graphic"
    assert len(res.graph.faces) >= 4
    assert float(np.mean(res.delta_e_map)) < 0.08
    # Verify center white counter (64, 64) and black letter ring (40, 40)
    assert np.mean(res.reconstruction_srgb[64, 64]) > 220.0
    assert np.mean(res.reconstruction_srgb[40, 40]) < 35.0


def test_gradient_portrait_segmentation_and_refinement() -> None:
    """Continuous-tone portrait yields >10 faces, decreasing error, no black collapse."""
    portrait = _make_gradient_portrait(128)
    res = run_planar_neural_refinement(
        portrait,
        rasterize_svg_resvg,
        provider=_make_mock_provider(),
        max_iters=2,
        budget_ms=5000.0,
    )
    assert res.mode == "photo"
    assert len(res.graph.faces) > 10
    assert len(res.mean_delta_e_history) >= 2
    assert res.mean_delta_e_history[-1] <= res.mean_delta_e_history[0] + 1e-6
    assert float(np.mean(res.reconstruction_srgb)) > 80.0


def test_svg_export_micro_stroke_toggle() -> None:
    """Toggling micro_stroke_width keeps path 'd' geometry identical."""
    logo = _make_nested_logo(64)
    qres = quantize_oklab_regions(logo)
    graph = build_planar_graph(qres.label_map, qres.palette_srgb)

    svg_with = export_planar_svg(graph, SvgExportConfig(micro_stroke_width=0.35))
    svg_none = export_planar_svg(graph, SvgExportConfig(micro_stroke_width=0.0))

    d_with = re.findall(r'd="([^"]+)"', svg_with)
    d_none = re.findall(r'd="([^"]+)"', svg_none)
    assert d_with == d_none
    assert 'stroke-width="0.35"' in svg_with
    assert 'stroke="none"' in svg_none


def test_real_weights_planar_smoke() -> None:
    """Run planar refiner with real ONNX weights when available."""
    model_path = Path("models/kurva_v3/backbone_fp32.onnx")
    manifest_path = Path("models/kurva_v3/manifest.json")
    if not model_path.exists():
        pytest.skip("Real ONNX weights not present")

    provider = OnnxHybridProvider(model_path=model_path, manifest_path=manifest_path)
    logo = _make_nested_logo(128)
    res = run_planar_neural_refinement(
        logo,
        rasterize_svg_resvg,
        provider=provider,
        max_iters=1,
        budget_ms=2500.0,
    )
    assert len(res.graph.faces) >= 4
    assert float(np.mean(res.delta_e_map)) < 0.08
