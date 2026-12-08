"""End-to-end Pure-Geometry vectorization pipeline (Stage 0 -> Stage 4)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from kurva_core.color import (
    estimate_blend_gamma,
    estimate_edge_blur,
    estimate_noise_sigma,
    preprocess_dual_space,
)
from kurva_core.fields.pure_geometry import PureGeometryProvider
from kurva_core.serialize.containment import build_containment_dag
from kurva_core.serialize.gradients import analyze_face_fills
from kurva_core.serialize.svg_export import SvgMode, export_svg
from kurva_core.solver.alm_solver import solve_alm_curves
from kurva_core.solver.mdl_dp import solve_mdl_dp
from kurva_core.solver.primitives import Primitive
from kurva_core.solver.structural_relations import detect_structural_relations
from kurva_core.solver.subpixel_lbfgs import refine_chain_lbfgs
from kurva_core.topology.dcel import build_dcel
from kurva_core.topology.regions import build_merged_regions
from kurva_core.topology.watershed import run_field_guided_watershed


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Configuration for the v3.1-PureGeometry vectorization pipeline."""

    tau_merge: float = 0.04
    w_max: int = 48
    lambda_mdl: float = 0.45
    eta_junc: float = 1.5
    lbfgs_iters: int = 9
    enable_subsolver_3c: bool = True
    enable_gradients: bool = True
    tau_snap: float = 2.5


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Structured output and stage timing diagnostics from vectorize_pure_geometry."""

    svg: str
    mode: SvgMode
    topology_hash: str
    num_faces: int
    num_primitives: int
    timings_ms: dict[str, float]


def vectorize_pure_geometry(
    image_srgb: np.ndarray,
    mode: SvgMode = "watertight_stacked",
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Vectorize an sRGB image using the v3.1-PureGeometry Stage 0-4 pipeline."""
    cfg = config or PipelineConfig()
    timings: dict[str, float] = {}
    h, w = image_srgb.shape[:2]

    t0 = time.perf_counter()
    dual = preprocess_dual_space(image_srgb)
    blend_gamma = estimate_blend_gamma(image_srgb)
    noise_sigma = estimate_noise_sigma(dual.linear_rgb)
    edge_blur = estimate_edge_blur(dual.linear_rgb)
    timings["stage0_ms"] = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    field = PureGeometryProvider().compute(
        image_srgb=image_srgb,
        linear_rgb=dual.linear_rgb,
        oklab=dual.oklab,
        blend_gamma=blend_gamma,
        noise_sigma=noise_sigma,
        edge_blur=edge_blur,
    )
    timings["stage1_ms"] = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    ws = run_field_guided_watershed(field)
    merged = build_merged_regions(ws.labels, dual.oklab, tau_merge=cfg.tau_merge)
    dcel = build_dcel(merged, junction_nodes=ws.junction_nodes, wire_polylines=ws.wire_polylines)
    timings["stage2_ms"] = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    prob_c0 = field[..., 5].astype(np.float64)
    udf = field[..., 0].astype(np.float64)
    face_primitives: dict[int, list[Primitive]] = {}
    num_prims = 0
    for fid, face in dcel.faces.items():
        if face.is_exterior or face.outer_he < 0:
            continue
        poly = dcel.face_polygon(fid)
        if len(poly) < 3:
            continue
        closed_pts = poly + [poly[0]]
        refined = refine_chain_lbfgs(closed_pts, field, dual.linear_rgb, max_iter=cfg.lbfgs_iters)
        fitted = solve_mdl_dp(
            refined,
            prob_c0=prob_c0,
            w_max=cfg.w_max,
            lambda_mdl=cfg.lambda_mdl,
            eta_junc=cfg.eta_junc,
        )
        face_primitives[fid] = fitted.primitives
        num_prims += len(fitted.primitives)

    if cfg.enable_subsolver_3c and face_primitives:
        rel_report = detect_structural_relations(face_primitives)
        if rel_report.relations:
            locked = {(v.x, v.y) for v in dcel.vertices.values() if v.locked}
            alm_res = solve_alm_curves(
                face_primitives,
                rel_report.relations,
                udf=udf,
                locked_coords=locked,
                tau_snap=cfg.tau_snap,
            )
            face_primitives = alm_res.face_primitives

    wire_primitives: list[tuple[list[Primitive], tuple[float, float, float]]] = []
    for wire_pts in ws.wire_polylines:
        refined_w = refine_chain_lbfgs(wire_pts, field, dual.linear_rgb, max_iter=cfg.lbfgs_iters)
        fitted_w = solve_mdl_dp(
            refined_w,
            prob_c0=prob_c0,
            w_max=cfg.w_max,
            lambda_mdl=cfg.lambda_mdl,
            eta_junc=cfg.eta_junc,
        )
        px = int(np.clip(round(wire_pts[0][0] - 0.5), 0, w - 1))
        py = int(np.clip(round(wire_pts[0][1] - 0.5), 0, h - 1))
        w_col = tuple(float(c) for c in dual.oklab[py, px])
        wire_primitives.append((fitted_w.primitives, (w_col[0], w_col[1], w_col[2])))
        num_prims += len(fitted_w.primitives)
    timings["stage3_ms"] = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    dag = build_containment_dag(dcel)
    face_fills = (
        analyze_face_fills(merged.labels, dual.oklab, dag.ordered_faces)
        if cfg.enable_gradients
        else None
    )
    svg = export_svg(
        dcel=dcel,
        face_primitives=face_primitives,
        wire_primitives=wire_primitives,
        width=w,
        height=h,
        mode=mode,
        dag=dag,
        face_fills=face_fills,
    )
    timings["stage4_ms"] = (time.perf_counter() - t4) * 1000.0
    timings["total_ms"] = sum(timings.values())

    return PipelineResult(
        svg=svg,
        mode=mode,
        topology_hash=dcel.topology_hash(),
        num_faces=len(dag.ordered_faces),
        num_primitives=num_prims,
        timings_ms=timings,
    )


__all__ = ["PipelineConfig", "PipelineResult", "vectorize_pure_geometry"]
