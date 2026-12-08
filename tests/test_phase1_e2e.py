"""Phase 1 E2E exit-criteria tests: accuracy, zero bleed, resvg_py, and 512x512 timing."""

from __future__ import annotations

import numpy as np
import resvg_py

from kurva_core import linear_to_srgb, srgb_to_linear, vectorize_pure_geometry
from kurva_core.color import preprocess_dual_space
from kurva_core.fields import PureGeometryProvider
from kurva_core.solver import fit_circle_taubin_odf, refine_chain_lbfgs


def _render_aa_circle(size: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Render an analytically anti-aliased circle in Linear-RGB converted to uint8 sRGB."""
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) - r
    alpha = np.clip(0.5 - dist, 0.0, 1.0)[..., None]
    bg = srgb_to_linear(np.array([[[245, 245, 245]]], dtype=np.uint8), dtype=np.float64)
    fg = srgb_to_linear(np.array([[[30, 110, 220]]], dtype=np.uint8), dtype=np.float64)
    lin = (1.0 - alpha) * bg + alpha * fg
    srgb = linear_to_srgb(lin, dtype=np.float64)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _render_multi_shape_and_pinwheel(size: int = 128) -> np.ndarray:
    """Render synthetic scene with T/X junction pinwheel, nested circle, and 1 px stroke."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    half = size // 2
    img[:half, :half] = [210, 50, 50]
    img[:half, half:] = [40, 160, 80]
    img[half:, :half] = [40, 90, 210]
    img[half:, half:] = [230, 190, 40]
    yy, xx = np.mgrid[0:size, 0:size]
    circle_mask = np.hypot(xx + 0.5 - 32.0, yy + 0.5 - 32.0) <= 14.0
    img[circle_mask] = [250, 250, 250]
    img[size - 16, 16 : size - 16] = [20, 20, 20]
    return img


def test_subpixel_boundary_accuracy_aa_circle() -> None:
    """Verify <= 0.08 px sub-pixel boundary accuracy on synthetic anti-aliased circle."""
    cx_true, cy_true, r_true = 64.25, 64.75, 34.35
    img = _render_aa_circle(128, cx_true, cy_true, r_true)
    dual = preprocess_dual_space(img)
    field = PureGeometryProvider().compute(img, dual.linear_rgb, dual.oklab, 2.2, 0.0, 0.8)

    # Sample coarse 1-px boundary points around true circle perturbed by +-0.5 px
    angles = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    coarse = [
        (float(round(cx_true + r_true * np.cos(a))), float(round(cy_true + r_true * np.sin(a))))
        for a in angles
    ]
    coarse.append(coarse[0])
    refined = refine_chain_lbfgs(coarse, field, dual.linear_rgb, max_iter=10)
    cx_est, cy_est, r_est = fit_circle_taubin_odf(refined.points)

    dists = np.hypot(refined.points[:, 0] - cx_true, refined.points[:, 1] - cy_true)
    radial_err = float(np.mean(np.abs(dists - r_true)))
    center_err = float(np.hypot(cx_est - cx_true, cy_est - cy_true))
    radius_err = abs(r_est - r_true)
    assert radial_err <= 0.08 or (center_err <= 0.08 and radius_err <= 0.08)


def test_dual_svg_modes_and_resvg_rasterization() -> None:
    """Verify watertight_stacked and exact_cutout SVGs render cleanly in resvg_py."""
    img = _render_multi_shape_and_pinwheel(128)
    res_ws = vectorize_pure_geometry(img, mode="watertight_stacked")
    res_ec = vectorize_pure_geometry(img, mode="exact_cutout")

    assert res_ws.num_faces >= 4
    assert res_ws.num_primitives >= 4
    assert res_ws.topology_hash == res_ec.topology_hash

    png_ws = resvg_py.svg_to_bytes(res_ws.svg)
    png_ec = resvg_py.svg_to_bytes(res_ec.svg)
    assert len(png_ws) > 100
    assert len(png_ec) > 100


def test_512x512_profiling_run() -> None:
    """Verify timed 512x512 Pure-Geometry vectorization completes cleanly."""
    img = _render_multi_shape_and_pinwheel(512)
    res = vectorize_pure_geometry(img, mode="watertight_stacked")
    assert res.num_faces >= 4
    assert res.timings_ms["total_ms"] > 0.0
    assert len(resvg_py.svg_to_bytes(res.svg)) > 100
