"""Unit and regression tests for inverse sub-pixel PSF and elastica optimization."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

from kurva_core.inference.neural_boundary_refiner import run_planar_neural_refinement
from kurva_core.inference.oklab_colorspace import srgb_to_oklab
from kurva_core.inference.oklab_quantizer import quantize_oklab_regions
from kurva_core.inference.profile_presets import get_profile_preset
from kurva_core.topology.breakpoint_selector import (
    compute_elastica_energy,
    select_global_breakpoints,
)
from kurva_core.topology.elastica_optimizer import optimize_planar_graph, optimize_span_elastica
from kurva_core.topology.planar_graph import build_planar_graph
from kurva_core.topology.subpixel_psf_renderer import (
    compute_psf_data_energy,
    extract_boundary_ribbon,
)
from kurva_eval.real_image_eval import rasterize_svg_resvg


def _sample_bezier_pts(seg: object, n: int = 25) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    u = 1.0 - t
    p0 = np.asarray(seg.p0, dtype=np.float64)[None, :]
    p1 = np.asarray(seg.p1, dtype=np.float64)[None, :]
    p2 = np.asarray(seg.p2, dtype=np.float64)[None, :]
    p3 = np.asarray(seg.p3, dtype=np.float64)[None, :]
    return (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3


def test_subpixel_diagonal_line_alignment_and_straightness() -> None:
    """Anti-aliased diagonal edge recovers < 0.15 px alignment without waviness."""
    h, w = 96, 96
    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5
    # True line: 0.65 * x - y + 15.37 = 0
    nx, ny = 0.65, -1.0
    norm = math.hypot(nx, ny)
    signed_d = (nx * xs + ny * ys + 15.37) / norm
    alpha = 0.5 * (1.0 + erf(signed_d / (0.55 * math.sqrt(2.0))))
    img = np.clip(np.rint(alpha[..., None] * 255.0), 0, 255).astype(np.uint8)
    img_rgb = np.repeat(img, 3, axis=2)

    q_res = quantize_oklab_regions(
        img_rgb, max_colors=2, profile_config=get_profile_preset("logo")
    )
    graph = build_planar_graph(q_res.label_map, q_res.palette_srgb)
    oklab = srgb_to_oklab(img_rgb.astype(np.float32) / 255.0)
    optimize_planar_graph(graph, oklab, profile_name="logo")

    interior_edges = [e for e in graph.edges if e.left_face >= 0 and e.right_face >= 0]
    assert len(interior_edges) == 1
    edge = interior_edges[0]
    # Straight line promotion should keep segment count minimal (<= 2).
    assert len(edge.primitives) <= 2

    sampled = np.vstack([_sample_bezier_pts(s, 30) for s in edge.primitives])
    # Exclude 3 px near image borders where junctions/endpoints are pinned.
    mid = sampled[(sampled[:, 0] > 4.0) & (sampled[:, 0] < w - 4.0)]
    assert len(mid) >= 10
    perp_err = np.abs(nx * mid[:, 0] + ny * mid[:, 1] + 15.37) / norm
    assert float(np.mean(perp_err)) < 0.15


def test_subpixel_curved_arc_alignment() -> None:
    """Anti-aliased circular arc recovers < 0.15 px radial accuracy."""
    h, w = 96, 96
    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5
    cx, cy, radius = 48.3, 48.2, 26.4
    signed_d = radius - np.hypot(xs - cx, ys - cy)
    alpha = 0.5 * (1.0 + erf(signed_d / (0.55 * math.sqrt(2.0))))
    img = np.clip(np.rint(alpha[..., None] * 240.0 + 10.0), 0, 255).astype(np.uint8)
    img_rgb = np.repeat(img, 3, axis=2)

    q_res = quantize_oklab_regions(
        img_rgb, max_colors=2, profile_config=get_profile_preset("logo")
    )
    graph = build_planar_graph(q_res.label_map, q_res.palette_srgb)
    oklab = srgb_to_oklab(img_rgb.astype(np.float32) / 255.0)
    optimize_planar_graph(graph, oklab, profile_name="logo")

    interior_edges = [e for e in graph.edges if e.left_face >= 0 and e.right_face >= 0]
    assert len(interior_edges) == 1
    sampled = np.vstack([_sample_bezier_pts(s, 20) for s in interior_edges[0].primitives])
    radial_err = np.abs(np.hypot(sampled[:, 0] - cx, sampled[:, 1] - cy) - radius)
    assert float(np.mean(radial_err)) < 0.15


def test_sharp_c0_corner_and_elastica_smoothing() -> None:
    """Sharp C0 corner is preserved while staircase flanks smooth via elastica."""
    # Build a staircase chevron with a 90-deg corner at index 20 -> (30, 10).
    left = np.array([[10 + i, 30 - i] for i in range(21)], dtype=np.float64)
    right = np.array([[30 + i, 10 + i] for i in range(1, 21)], dtype=np.float64)
    pts = np.vstack([left, right])
    # Add staircase jitter along flanks.
    pts[2:18:2, 1] += 0.45
    pts[23:38:2, 1] -= 0.45

    bps = select_global_breakpoints(pts, None, None, corner_angle_deg=115.0, is_closed=False)
    assert any(abs(b - 20) <= 2 for b in bps)

    e_before = compute_elastica_energy(pts[:21])
    opt_left = optimize_span_elastica(pts[:21], None, lambda1=0.08, lambda2=0.04)
    e_after = compute_elastica_energy(opt_left)
    assert e_after < e_before
    # Endpoints (including corner) remain strictly locked.
    assert np.allclose(opt_left[0], pts[0])
    assert np.allclose(opt_left[-1], pts[20])


def test_portrait_contrast_ribbon_weighting_and_halo_removal() -> None:
    """High-contrast portrait edges match PSF while low-contrast shading stays smooth."""
    h, w = 128, 128
    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5
    img = np.zeros((h, w, 3), dtype=np.float64)
    img[..., 0], img[..., 1], img[..., 2] = 34.0, 145.0, 24.0  # Green studio backdrop

    # High-contrast white headwear circle on top.
    w_hat = 0.5 * (1.0 + erf((24.3 - np.hypot(xs - 64.0, ys - 42.0)) / (0.55 * math.sqrt(2.0))))
    img = w_hat[..., None] * np.array([245.0, 245.0, 245.0]) + (1.0 - w_hat[..., None]) * img

    # Skin face below headwear with a subtle low-contrast shading contour.
    gx = np.broadcast_to(xs, (h, w))
    in_face = np.hypot((gx - 64.0) / 22.0, (ys - 76.0) / 26.0) < 1.0
    skin_light = np.array([224.0, 184.0, 154.0])
    skin_shade = np.array([216.0, 176.0, 146.0])
    img[in_face] = np.where((gx[in_face, None] > 66.0), skin_shade, skin_light)
    img_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    oklab = srgb_to_oklab(img_u8.astype(np.float32) / 255.0)

    c_green = oklab[5, 5]
    c_hat = oklab[42, 64]
    c_skin_l = oklab[76, 56]
    c_skin_r = oklab[76, 76]
    pts_dummy = np.array([[40.0, 42.0], [50.0, 42.0], [60.0, 42.0]])
    rib_high = extract_boundary_ribbon(
        pts_dummy, oklab, c_hat, c_green, profile_name="photo", photo_contrast_threshold=0.12
    )
    rib_low = extract_boundary_ribbon(
        np.array([[66.0, 65.0], [66.0, 75.0], [66.0, 85.0]]),
        oklab,
        c_skin_l,
        c_skin_r,
        profile_name="photo",
        photo_contrast_threshold=0.12,
    )
    assert rib_high is not None and rib_high.data_weight == 1.0 and rib_high.smooth_scale == 1.0
    assert rib_low is not None and rib_low.data_weight < 1.0 and rib_low.smooth_scale > 1.0
    assert compute_psf_data_energy(pts_dummy, rib_high) >= 0.0

    res = run_planar_neural_refinement(
        img_u8, rasterize_svg_resvg, profile="photo", max_iters=1, budget_ms=2500.0
    )
    assert res.mean_delta_e_history[-1] < 0.025
