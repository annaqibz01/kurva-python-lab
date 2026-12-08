"""Phase 2 tests: 1D Mumford-Shah gradients, translucent peeling, and Cross-Face Albedo Merge."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from kurva_core import linear_to_srgb, srgb_to_linear, vectorize_pure_geometry
from kurva_core.color import preprocess_dual_space
from kurva_core.serialize.albedo_merge import merge_cross_face_albedos
from kurva_core.serialize.containment import build_containment_dag
from kurva_core.serialize.gradients import (
    FaceFill,
    GradientStop,
    LinearGradientDef,
    analyze_face_fills,
)
from kurva_core.serialize.svg_export import export_svg
from kurva_core.solver.primitives import LineSegment
from kurva_core.topology.dcel import build_dcel
from kurva_core.topology.regions import build_merged_regions
from kurva_eval.metrics import compute_ciede2000_mean, rasterize_svg_resvg


def _render_linear_gradient_box(size: int = 256) -> np.ndarray:
    """Render a rectangle filled with a smooth horizontal linear gradient."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    x = np.linspace(0.0, 1.0, size - 32)[None, :, None]
    c0 = np.array([[[220.0, 60.0, 40.0]]], dtype=np.float64)
    c1 = np.array([[[40.0, 90.0, 220.0]]], dtype=np.float64)
    img[16 : size - 16, 16 : size - 16] = np.clip(np.round((1.0 - x) * c0 + x * c1), 0, 255).astype(
        np.uint8
    )
    return img


def _render_radial_gradient_circle(size: int = 128) -> np.ndarray:
    """Render a disc filled with a smooth radial gradient."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.hypot(xx + 0.5 - size * 0.5, yy + 0.5 - size * 0.5)
    r = size * 0.35
    u = np.clip(dist / r, 0.0, 1.0)[..., None]
    c0 = srgb_to_linear(np.array([[[250, 220, 70]]], dtype=np.uint8), dtype=np.float64)
    c1 = srgb_to_linear(np.array([[[200, 50, 50]]], dtype=np.uint8), dtype=np.float64)
    lin = (1.0 - u) * c0 + u * c1
    srgb = np.clip(np.round(linear_to_srgb(lin, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    mask = dist <= r
    img[mask] = srgb[mask]
    return img


def test_linear_and_radial_gradient_recovery_ciede2000() -> None:
    """Verify linear and radial gradient recovery and resvg_py roundtrip CIEDE2000 <= 0.25."""
    lin_img = _render_linear_gradient_box(256)
    res_lin = vectorize_pure_geometry(lin_img, mode="watertight_stacked")
    assert "<linearGradient" in res_lin.svg
    rast_lin = rasterize_svg_resvg(res_lin.svg, 256, 256)
    assert compute_ciede2000_mean(lin_img, rast_lin) <= 0.25

    rad_img = _render_radial_gradient_circle(128)
    dual = preprocess_dual_space(rad_img)
    yy, xx = np.mgrid[0:128, 0:128]
    labels = np.where(np.hypot(xx + 0.5 - 64.0, yy + 0.5 - 64.0) <= 44.8, 1, 0).astype(np.int32)
    fills = analyze_face_fills(labels, dual.oklab, [1])
    assert fills[1].base_gradient is not None
    assert fills[1].base_gradient.grad_id.startswith("grad_rad_")


def test_soft_shadow_peeling_and_cross_face_albedo_merge() -> None:
    """Verify adjacent faces with matching base albedo + peeled shadow unify into 1 base path."""
    # Construct two adjacent rectangular faces (1 and 2) sharing x=64 edge,
    # both having identical base albedo (0.75, 0.02, 0.02) and face 2 carrying a peeled shadow.
    labels = np.zeros((128, 128), dtype=np.int32)
    labels[16:112, 16:64] = 1
    labels[16:112, 64:112] = 2
    base_col = (0.75, 0.02, 0.02)
    oklab_img = np.zeros((128, 128, 3), dtype=np.float64)
    oklab_img[labels == 1] = base_col
    oklab_img[labels == 2] = (0.75, 0.02, 0.12)
    merged = build_merged_regions(labels, oklab_img, tau_merge=0.0)
    dcel = build_dcel(merged)
    dag = build_containment_dag(dcel)
    face_prims = {}
    for fid in dag.ordered_faces:
        poly = dcel.face_polygon(fid)
        face_prims[fid] = [
            LineSegment(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))
        ]
    ov_grad = LinearGradientDef(
        grad_id="grad_ov_2",
        x1=64.0,
        y1=64.0,
        x2=112.0,
        y2=64.0,
        stops=[
            GradientStop(0.0, (0.0, 0.0, 0.0), opacity=0.0),
            GradientStop(1.0, (0.0, 0.0, 0.0), opacity=0.45),
        ],
    )
    fills = {
        1: FaceFill(base_color=base_col),
        2: FaceFill(base_color=base_col, overlays=[ov_grad]),
    }

    items = merge_cross_face_albedos(dcel, dag, face_prims, fills)
    assert len(items) == 1
    assert set(items[0].face_ids) == {1, 2}
    assert len(items[0].overlays) == 1

    svg = export_svg(
        dcel, face_prims, [], 128, 128, mode="watertight_stacked", dag=dag, face_fills=fills
    )
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    paths = root.findall(f"{ns}path")
    # 1 unified base path + 1 translucent shadow overlay path
    assert len(paths) == 2
    assert 'stop-opacity="0.450"' in svg
    rast = rasterize_svg_resvg(svg, 128, 128)
    assert np.all(rast[64, 64] < 245)  # zero background-bleed gap at shared edge
