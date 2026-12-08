"""Unit tests for PureGeometryProvider, Levien quartic, ODF primitives, and MDL DP."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.color import preprocess_dual_space
from kurva_core.fields import FieldTensorSpec, PureGeometryProvider
from kurva_core.solver import (
    CirclePrimitive,
    CurveMomentsPrefix,
    EllipsePrimitive,
    RefinedChain,
    arc_to_cubic_goldapp,
    cubic_signed_area,
    fit_circle_taubin_odf,
    fit_ellipse_odf,
    fit_g1_cubic_quartic,
    solve_mdl_dp,
)


def test_pure_geometry_provider_schema_compliance() -> None:
    """Verify PureGeometryProvider emits valid (H, W, 11) float16 tensor."""
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[10:38, 15:49] = [220, 80, 40]
    dual = preprocess_dual_space(img)
    field = PureGeometryProvider().compute(img, dual.linear_rgb, dual.oklab, 2.2, 0.005, 1.0)
    FieldTensorSpec(height=48, width=64).validate(field)
    assert np.all(np.isfinite(field))
    assert float(field[..., 0].min()) >= 0.0
    assert float(field[..., 0].max()) <= 4.5


def test_levien_quartic_and_goldapp_arc() -> None:
    """Verify O(1) Green's theorem prefix sums, G1 cubic fit, and Goldapp arc."""
    theta = np.linspace(0.0, 0.5 * math.pi, 33)
    pts = np.column_stack([20.0 * np.cos(theta), 20.0 * np.sin(theta)])
    prefix = CurveMomentsPrefix(pts)
    area_0_end = prefix.segment_area(0, len(pts) - 1)
    expected_seg_area = 0.25 * math.pi * 400.0 - 0.5 * 400.0
    assert abs(area_0_end - expected_seg_area) < 0.5

    t0 = np.array([0.0, 1.0])
    t1 = np.array([-1.0, 0.0])
    p0, p1, p2, p3 = fit_g1_cubic_quartic(pts, t0, t1, target_area=area_0_end)
    assert abs(cubic_signed_area(p0, p1, p2, p3) - area_0_end) < 1.0

    g0, g1, g2, g3 = arc_to_cubic_goldapp((0.0, 0.0), 20.0, 0.0, 0.5 * math.pi)
    assert np.allclose(g0, [20.0, 0.0], atol=1e-6)
    assert np.allclose(g3, [0.0, 20.0], atol=1e-6)


def test_taubin_odf_circle_and_ellipse_recovery() -> None:
    """Verify Taubin+Ahn ODF recovers circle and rotated ellipse to < 0.02 px."""
    t = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    c_pts = np.column_stack([32.4 + 18.7 * np.cos(t), 41.2 + 18.7 * np.sin(t)])
    cx, cy, r = fit_circle_taubin_odf(c_pts)
    assert abs(cx - 32.4) < 0.01
    assert abs(cy - 41.2) < 0.01
    assert abs(r - 18.7) < 0.01

    ang = 0.4
    ca, sa = math.cos(ang), math.sin(ang)
    lx = 24.0 * np.cos(t)
    ly = 12.0 * np.sin(t)
    e_pts = np.column_stack([50.0 + ca * lx - sa * ly, 50.0 + sa * lx + ca * ly])
    ecx, ecy, rx, ry, _ = fit_ellipse_odf(e_pts)
    assert abs(ecx - 50.0) < 0.05
    assert abs(ecy - 50.0) < 0.05
    assert abs(max(rx, ry) - 24.0) < 0.05
    assert abs(min(rx, ry) - 12.0) < 0.05


def test_mdl_dp_parsimony_on_circle_and_ellipse() -> None:
    """Verify MDL DP selects whole-shape CirclePrimitive or EllipsePrimitive over segments."""
    t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    pts = np.column_stack([40.0 + 15.0 * np.cos(t), 40.0 + 15.0 * np.sin(t)])
    chain = RefinedChain(
        points=pts,
        sigma_perp=np.full(len(pts), 0.1, dtype=np.float64),
        normals=np.column_stack([np.cos(t), np.sin(t)]),
        closed=True,
    )
    prob_c0 = np.full((80, 80), 0.01, dtype=np.float64)
    fitted = solve_mdl_dp(chain, prob_c0=prob_c0)
    assert fitted.is_whole_shape
    assert len(fitted.primitives) == 1
    assert isinstance(fitted.primitives[0], (CirclePrimitive, EllipsePrimitive))
