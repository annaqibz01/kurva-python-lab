"""Closed-loop A/B evaluation helpers comparing baseline vs Phase 4 Kurva v3."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from kurva_core.inference import (
    AnytimeBudgetGovernor,
    DualResolutionSparseTiler,
    OklabResidualRefiner,
    OnnxHybridProvider,
)
from kurva_core.pipeline import (
    PipelineConfig,
    Primitive,
    SvgMode,
    analyze_face_fills,
    build_containment_dag,
    build_dcel,
    build_merged_regions,
    detect_structural_relations,
    export_svg,
    preprocess_dual_space,
    refine_chain_lbfgs,
    run_field_guided_watershed,
    solve_alm_curves,
    solve_mdl_dp,
    vectorize_pure_geometry,
)
from kurva_eval.ab_visuals import compute_delta_e_stats, save_delta_e_comparison
from kurva_eval.metrics import count_svg_primitives_and_params, rasterize_svg_resvg


def load_srgb_image(image_path: str | Path) -> np.ndarray:
    """Load PNG, JPG, or WEBP image into an (H, W, 3) uint8 sRGB array."""
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _fast_region_reconstruct(field_chw: np.ndarray, target_srgb: np.ndarray) -> np.ndarray:
    """Fast watershed-guided color reconstruction in float32 [0, 1] sRGB."""
    field_hwc = np.transpose(field_chw, (1, 2, 0)).astype(np.float32)
    ws = run_field_guided_watershed(field_hwc)
    labels = ws.labels
    recon = np.zeros_like(target_srgb, dtype=np.float32)
    target_f = target_srgb.astype(np.float32) / 255.0
    for lbl in range(1, int(labels.max()) + 1):
        mask = labels == lbl
        if np.any(mask):
            recon[mask] = target_f[mask].mean(axis=0)
    return recon


def vectorize_from_field(
    image_srgb: np.ndarray,
    field_hwc: np.ndarray,
    mode: SvgMode = "watertight_stacked",
    config: PipelineConfig | None = None,
) -> tuple[str, int]:
    """Run Stage 2-4 curve solver from a precomputed (H, W, 11) perception field."""
    cfg = config or PipelineConfig()
    h, w = image_srgb.shape[:2]
    dual = preprocess_dual_space(image_srgb)

    ws = run_field_guided_watershed(field_hwc)
    merged = build_merged_regions(ws.labels, dual.oklab, tau_merge=cfg.tau_merge)
    dcel = build_dcel(merged, junction_nodes=ws.junction_nodes, wire_polylines=ws.wire_polylines)

    prob_c0 = field_hwc[..., 5].astype(np.float64)
    udf = field_hwc[..., 0].astype(np.float64)
    face_primitives: dict[int, list[Primitive]] = {}
    num_prims = 0

    for fid, face in dcel.faces.items():
        if face.is_exterior or face.outer_he < 0:
            continue
        poly = dcel.face_polygon(fid)
        if len(poly) < 3:
            continue
        refined = refine_chain_lbfgs(
            poly + [poly[0]], field_hwc, dual.linear_rgb, max_iter=cfg.lbfgs_iters
        )
        fitted = solve_mdl_dp(
            refined, prob_c0=prob_c0, w_max=cfg.w_max,
            lambda_mdl=cfg.lambda_mdl, eta_junc=cfg.eta_junc,
        )
        face_primitives[fid] = fitted.primitives
        num_prims += len(fitted.primitives)

    if cfg.enable_subsolver_3c and face_primitives:
        rel_report = detect_structural_relations(face_primitives)
        if rel_report.relations:
            locked = {(v.x, v.y) for v in dcel.vertices.values() if v.locked}
            alm_res = solve_alm_curves(
                face_primitives, rel_report.relations, udf=udf,
                locked_coords=locked, tau_snap=cfg.tau_snap,
            )
            face_primitives = alm_res.face_primitives

    wire_primitives: list[tuple[list[Primitive], tuple[float, float, float]]] = []
    for wire_pts in ws.wire_polylines:
        refined_w = refine_chain_lbfgs(
            wire_pts, field_hwc, dual.linear_rgb, max_iter=cfg.lbfgs_iters
        )
        fitted_w = solve_mdl_dp(
            refined_w, prob_c0=prob_c0, w_max=cfg.w_max,
            lambda_mdl=cfg.lambda_mdl, eta_junc=cfg.eta_junc,
        )
        wire_primitives.append((fitted_w.primitives, (0.0, 0.0, 0.0)))
        num_prims += len(fitted_w.primitives)

    dag = build_containment_dag(dcel)
    face_fills = analyze_face_fills(merged, dual.oklab, list(face_primitives.keys()))
    svg_text = export_svg(
        dcel, face_primitives, wire_primitives, w, h,
        mode=mode, dag=dag, face_fills=face_fills,
    )
    return svg_text, num_prims


def run_ab_evaluation(
    image_path: str | Path,
    out_dir: str | Path = "eval_output",
    *,
    budget_ms: float = 2500.0,
    saliency_threshold: float = 0.05,
    max_iters: int = 2,
    provider: OnnxHybridProvider | None = None,
) -> dict[str, Any]:
    """Run closed-loop A/B vectorization and write diagnostic artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_srgb = load_srgb_image(image_path)
    h, w = target_srgb.shape[:2]

    t0 = time.perf_counter()
    base_res = vectorize_pure_geometry(target_srgb)
    base_ms = (time.perf_counter() - t0) * 1000.0
    (out_path / "baseline.svg").write_text(base_res.svg, encoding="utf-8")
    base_render = rasterize_svg_resvg(base_res.svg, width=w, height=h)
    Image.fromarray(base_render).save(out_path / "baseline_render.png")
    base_de_map, base_mean_de, base_p95_de = compute_delta_e_stats(target_srgb, base_render)
    base_svg_stats = count_svg_primitives_and_params(base_res.svg)

    onnx_provider = provider or OnnxHybridProvider()
    tile_size = min(256, max(16, min(h, w)))
    overlap = min(32, max(0, tile_size // 8))
    governor = AnytimeBudgetGovernor(budget_ms=budget_ms)
    tiler = DualResolutionSparseTiler(
        onnx_provider, tile_size=tile_size, overlap=overlap,
        saliency_threshold=saliency_threshold,
    )
    refiner = OklabResidualRefiner(
        onnx_provider, tile_size=tile_size, overlap=overlap,
        max_refinement_iters=max_iters,
    )

    t1 = time.perf_counter()
    tiling_res = tiler.run(target_srgb, budget_governor=governor)
    init_recon = _fast_region_reconstruct(tiling_res.field, target_srgb)
    refined = refiner.refine(
        target_srgb, tiling_res.field, init_recon,
        lambda fld: _fast_region_reconstruct(fld, target_srgb),
        budget_governor=governor,
    )
    field_hwc = np.transpose(refined.field, (1, 2, 0)).astype(np.float32)
    hybrid_svg, hybrid_segments = vectorize_from_field(target_srgb, field_hwc)
    hybrid_ms = (time.perf_counter() - t1) * 1000.0

    (out_path / "hybrid_v3.svg").write_text(hybrid_svg, encoding="utf-8")
    hybrid_render = rasterize_svg_resvg(hybrid_svg, width=w, height=h)
    Image.fromarray(hybrid_render).save(out_path / "hybrid_v3_render.png")
    hyb_de_map, hyb_mean_de, hyb_p95_de = compute_delta_e_stats(target_srgb, hybrid_render)
    hyb_svg_stats = count_svg_primitives_and_params(hybrid_svg)

    save_delta_e_comparison(base_de_map, hyb_de_map, out_path / "delta_e_comparison.png")

    skip_ratio = (
        tiling_res.skipped_tiles / tiling_res.total_tiles if tiling_res.total_tiles > 0 else 0.0
    )
    metrics: dict[str, Any] = {
        "image": str(image_path),
        "dimensions": {"width": w, "height": h},
        "config": {
            "budget_ms": budget_ms,
            "saliency_threshold": saliency_threshold,
            "max_iters": max_iters,
        },
        "baseline": {
            "wall_clock_ms": round(base_ms, 3),
            "mean_delta_e_ok": round(base_mean_de, 6),
            "p95_delta_e_ok": round(base_p95_de, 6),
            "bezier_segments": int(base_res.num_primitives),
            "svg_stats": base_svg_stats,
        },
        "hybrid_v3": {
            "wall_clock_ms": round(hybrid_ms, 3),
            "mean_delta_e_ok": round(hyb_mean_de, 6),
            "p95_delta_e_ok": round(hyb_p95_de, 6),
            "bezier_segments": int(hybrid_segments),
            "active_tiles": int(tiling_res.active_tiles),
            "skipped_tiles": int(tiling_res.skipped_tiles),
            "total_tiles": int(tiling_res.total_tiles),
            "tile_skip_ratio": round(skip_ratio, 4),
            "refined_tiles": int(refined.refined_tile_count),
            "refinement_iters": int(refined.iterations_run),
            "svg_stats": hyb_svg_stats,
        },
        "delta": {
            "mean_delta_e_ok_improvement": round(base_mean_de - hyb_mean_de, 6),
            "p95_delta_e_ok_improvement": round(base_p95_de - hyb_p95_de, 6),
            "latency_diff_ms": round(hybrid_ms - base_ms, 3),
            "segment_diff": int(hybrid_segments - base_res.num_primitives),
        },
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
