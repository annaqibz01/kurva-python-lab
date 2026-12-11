"""Variational elastica curvature optimizer and straight/G1 Bezier promoter."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from kurva_core.export.svg_planar_exporter import BezierSegment
from kurva_core.inference.oklab_colorspace import srgb_to_oklab
from kurva_core.topology.breakpoint_selector import (
    elastica_grad_interior,
    fit_optimized_span,
    select_global_breakpoints,
    straight_segments_from_polyline,
)
from kurva_core.topology.curve_smoother import bilinear_sample
from kurva_core.topology.planar_graph import PlanarGraph
from kurva_core.topology.subpixel_psf_renderer import (
    BoundaryRibbon,
    compute_psf_data_energy_and_grad,
    extract_boundary_ribbon,
    slice_ribbon,
)


def optimize_span_elastica(
    span_pts: np.ndarray,
    ribbon: BoundaryRibbon | None,
    *,
    lambda1: float = 0.08,
    lambda2: float = 0.04,
    psf_sigma: float = 0.55,
    maxiter: int = 18,
) -> np.ndarray:
    """Optimize interior control points of a span via L-BFGS-B minimizing E_data + E_elastica."""
    pts = span_pts.astype(np.float64, copy=True)
    if len(pts) <= 4 or float(np.hypot(*(pts[-1] - pts[0]))) < 3.5:
        return pts
    if len(pts) <= 7 and (ribbon is None or ribbon.smooth_scale > 1.5 or ribbon.delta_e_ok < 0.12):
        pts[1:-1] = 0.5 * pts[1:-1] + 0.25 * (pts[:-2] + pts[2:])
        return pts
    if len(pts) > 20:
        idx = np.unique(np.round(np.linspace(0, len(pts) - 1, 20)).astype(np.int32))
        pts = pts[idx]
    local_rib = slice_ribbon(ribbon, pts, pad=3.5)
    smooth_s = local_rib.smooth_scale if local_rib is not None else (
        ribbon.smooth_scale if ribbon is not None else 1.0
    )
    l1_eff, l2_eff = lambda1 * smooth_s, lambda2 * smooth_s
    x0 = pts[1:-1].ravel()
    bounds = [(float(v) - 1.25, float(v) + 1.25) for v in x0]

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        cur = np.vstack([pts[0:1], x.reshape(-1, 2), pts[-1:]])
        energy, g_el = elastica_grad_interior(cur, l1_eff, l2_eff)
        if local_rib is not None:
            e_d, g_d = compute_psf_data_energy_and_grad(cur, local_rib, sigma=psf_sigma)
            energy += e_d
            g_el = g_el + g_d[1:-1]
        return energy, g_el.ravel()

    res = minimize(
        _obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter}
    )
    return np.vstack([pts[0:1], res.x.reshape(-1, 2), pts[-1:]])


def optimize_planar_graph(
    graph: PlanarGraph,
    oklab_image: np.ndarray,
    *,
    field: np.ndarray | None = None,
    profile_name: str = "logo",
    corner_angle_deg: float = 115.0,
    bezier_tolerance_px: float = 0.55,
    allow_primitive_snap: bool = True,
    psf_sigma: float = 0.55,
    elastica_lambda1: float = 0.08,
    elastica_lambda2: float = 0.04,
    corner_penalty_beta: float = 0.025,
    photo_contrast_threshold: float = 0.12,
) -> int:
    """Optimize all SharedEdges using forward sub-pixel PSF + variational elastica."""
    face_oklab: dict[int, np.ndarray] = {}
    for face in graph.faces:
        rgb = np.array(face.color_srgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
        face_oklab[face.face_id] = srgb_to_oklab(rgb)[0, 0].astype(np.float64)

    junc_grid = np.zeros((graph.height + 1, graph.width + 1), dtype=bool)
    for jx, jy in graph.locked_junctions:
        if 0 <= jx <= graph.width and 0 <= jy <= graph.height:
            junc_grid[jy, jx] = True

    snapped_total = 0
    for edge in graph.edges:
        pts = edge.points.astype(np.float64, copy=False)
        if len(pts) <= 3 or edge.left_face < 0 or edge.right_face < 0:
            edge.primitives = straight_segments_from_polyline(pts)
            continue

        sampled = bilinear_sample(field, pts) if field is not None else None
        c_left = face_oklab.get(edge.left_face)
        c_right = face_oklab.get(edge.right_face)
        ribbon: BoundaryRibbon | None = None
        if c_left is not None and c_right is not None:
            ribbon = extract_boundary_ribbon(
                pts,
                oklab_image,
                c_left,
                c_right,
                junction_grid=junc_grid,
                is_closed=edge.is_closed,
                profile_name=profile_name,
                photo_contrast_threshold=photo_contrast_threshold,
            )

        bps = select_global_breakpoints(
            pts,
            sampled,
            ribbon,
            corner_angle_deg=corner_angle_deg,
            lambda1=elastica_lambda1,
            lambda2=elastica_lambda2,
            beta=corner_penalty_beta,
            psf_sigma=psf_sigma,
            is_closed=edge.is_closed,
        )

        if edge.is_closed and len(bps) == 2 and len(pts) >= 8:
            # Relax arbitrary split points on smooth closed loops with no junctions.
            pts = pts.copy()
            for idx in bps:
                p_prev = pts[(idx - 2) % len(pts)]
                p_next = pts[(idx + 2) % len(pts)]
                pts[idx] = 0.5 * pts[idx] + 0.25 * (p_prev + p_next)

        spans: list[np.ndarray] = []
        if edge.is_closed:
            for k in range(len(bps)):
                i0, i1 = bps[k], bps[(k + 1) % len(bps)]
                sub = pts[i0 : i1 + 1] if i0 < i1 else np.vstack([pts[i0:], pts[: i1 + 1]])
                if len(sub) >= 2:
                    spans.append(sub)
        else:
            for k in range(len(bps) - 1):
                sub = pts[bps[k] : bps[k + 1] + 1]
                if len(sub) >= 2:
                    spans.append(sub)

        edge_segs: list[BezierSegment] = []
        for span in spans:
            opt_span = optimize_span_elastica(
                span,
                ribbon,
                lambda1=elastica_lambda1,
                lambda2=elastica_lambda2,
                psf_sigma=psf_sigma,
            )
            segs, snapped = fit_optimized_span(
                opt_span,
                ribbon,
                bezier_tolerance_px=bezier_tolerance_px,
                psf_sigma=psf_sigma,
                allow_primitive_snap=allow_primitive_snap,
            )
            edge_segs.extend(segs)
            snapped_total += snapped
        edge.primitives = list(edge_segs)
    return snapped_total
