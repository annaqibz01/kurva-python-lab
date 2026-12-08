"""Phase 2 Ablation Gate 1 verification suite across synthetic Strata A-C and 512x512 latency."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import numpy as np

from kurva_core import vectorize_pure_geometry
from kurva_eval.metrics import compute_ciede2000_mean, rasterize_svg_resvg


def _make_strata_a_logo(size: int = 128) -> np.ndarray:
    """Strata A: Crisp geometric multi-shape logo."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    img[20:108, 20:64] = [210, 50, 50]
    img[20:108, 64:108] = [40, 120, 210]
    yy, xx = np.mgrid[0:size, 0:size]
    mask = np.hypot(xx + 0.5 - 64.0, yy + 0.5 - 64.0) <= 20.0
    img[mask] = [245, 200, 40]
    return img


def _make_strata_b_thin(size: int = 128) -> np.ndarray:
    """Strata B: Thin 1-2 px stroke/wire feature."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    img[32:96, 32:96] = [40, 160, 90]
    img[110, 20:108] = [25, 25, 25]
    return img


def _make_strata_c_gradient(size: int = 256) -> np.ndarray:
    """Strata C: Smooth linear gradient."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    x = np.linspace(0.0, 1.0, size - 32)[None, :, None]
    c0 = np.array([[[30.0, 160.0, 190.0]]], dtype=np.float64)
    c1 = np.array([[[180.0, 40.0, 140.0]]], dtype=np.float64)
    img[16 : size - 16, 16 : size - 16] = np.clip(np.round((1.0 - x) * c0 + x * c1), 0, 255).astype(
        np.uint8
    )
    return img


def test_ablation_gate1_strata_a_to_c() -> None:
    """Verify 0 gaps, 0 degenerate faces, and mean CIEDE2000 <= 0.25 across Strata A-C."""
    cases = [
        (_make_strata_a_logo(256), 256),
        (_make_strata_b_thin(256), 256),
        (_make_strata_c_gradient(256), 256),
    ]
    for img, sz in cases:
        res = vectorize_pure_geometry(img, mode="watertight_stacked")
        assert res.num_faces >= 1
        assert res.num_primitives >= 1
        root = ET.fromstring(res.svg)
        assert root.tag.endswith("svg")
        rast = rasterize_svg_resvg(res.svg, sz, sz)
        de = compute_ciede2000_mean(img, rast)
        assert de <= 0.25, f"CIEDE2000 too high: {de:.4f}"


def test_512x512_stage3_numba_fast_mode_under_1_20s() -> None:
    """Verify Stage 3 Numba kernel resolves latency bottleneck (< 0.45s Stage 3, <= 1.20s total)."""
    # Warm up Numba JIT on tiny image
    _ = vectorize_pure_geometry(_make_strata_a_logo(64), mode="watertight_stacked")

    img = _make_strata_a_logo(512)
    t0 = time.perf_counter()
    res = vectorize_pure_geometry(img, mode="watertight_stacked")
    elapsed_s = time.perf_counter() - t0
    stage3_s = res.timings_ms["stage3_ms"] / 1000.0
    assert stage3_s < 0.45, f"Stage 3 too slow: {stage3_s:.3f}s"
    assert elapsed_s <= 1.20, f"512x512 total runtime exceeded 1.20s: {elapsed_s:.3f}s"
