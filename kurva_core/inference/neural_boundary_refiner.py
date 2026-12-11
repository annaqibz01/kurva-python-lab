"""ONNX sub-pixel guidance and closed-loop Oklab planar face refinement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kurva_core.export.svg_planar_exporter import SvgExportConfig, export_planar_svg
from kurva_core.inference.budget_governor import AnytimeBudgetGovernor
from kurva_core.inference.oklab_quantizer import (
    _kmeans_pp_oklab,
    _oklab_to_srgb_uint8,
    _srgb_to_oklab,
    _to_srgb_float,
    quantize_oklab_regions,
)
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.inference.profile_presets import (
    ProfileName,
    VectorProfileConfig,
    resolve_profile_config,
)
from kurva_core.inference.profile_router import ProfileRoutingResult, SmartProfileRouter
from kurva_core.inference.sparse_tiling import DualResolutionSparseTiler
from kurva_core.topology.curve_smoother import smooth_planar_graph
from kurva_core.topology.planar_graph import PlanarGraph, build_planar_graph


@dataclass(slots=True)
class PlanarRefinementResult:
    """Output bundle from planar ONNX sub-pixel refinement."""

    graph: PlanarGraph
    svg: str
    reconstruction_srgb: np.ndarray
    delta_e_map: np.ndarray
    mean_delta_e_history: list[float]
    p95_delta_e_history: list[float]
    iterations_run: int
    active_tiles: int
    skipped_tiles: int
    total_tiles: int
    mode: str
    snapped_primitives: int
    routing: ProfileRoutingResult | None = None
    profile_config: VectorProfileConfig | None = None


def fit_planar_graph_curves(
    graph: PlanarGraph,
    field: np.ndarray | None,
    *,
    alpha_field: np.ndarray | None = None,
    oklab_L: np.ndarray | None = None,
    corner_angle_deg: float = 115.0,
    bezier_tolerance_px: float = 0.60,
    allow_primitive_snap: bool = True,
) -> int:
    """Fit 3-layer sub-pixel smoothed G1 Beziers across all SharedEdges."""
    return smooth_planar_graph(
        graph,
        alpha_field=alpha_field,
        oklab_L=oklab_L,
        field=field,
        corner_angle_deg=corner_angle_deg,
        bezier_tolerance_px=bezier_tolerance_px,
        allow_primitive_snap=allow_primitive_snap,
    )


def _split_worst_face(
    label_map: np.ndarray,
    graph: PlanarGraph,
    delta_e_map: np.ndarray,
    oklab: np.ndarray,
    min_area_px: int = 8,
    error_thresh: float = 0.012,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Locally split the highest-error PlanarFace into two Oklab sub-regions."""
    worst_face = None
    worst_err = error_thresh
    for face in graph.faces:
        if face.area_px < max(min_area_px * 3, 24):
            continue
        mask = graph.face_id_map == face.face_id
        if not np.any(mask):
            continue
        mean_err = float(np.mean(delta_e_map[mask]))
        if mean_err > worst_err:
            worst_err = mean_err
            worst_face = (face, mask)
    if worst_face is None:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    _, mask = worst_face
    pts = oklab[mask]
    centers = _kmeans_pp_oklab(pts, 2, max_iters=8)
    if float(np.linalg.norm(centers[0] - centers[1])) < 0.015:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    d0 = np.sum((pts - centers[0]) ** 2, axis=1)
    d1 = np.sum((pts - centers[1]) ** 2, axis=1)
    sub = d1 < d0
    if int(np.sum(sub)) < min_area_px or int(np.sum(~sub)) < min_area_px:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    new_lbl = int(np.max(label_map)) + 1
    out_map = label_map.copy()
    ys, xs = np.where(mask)
    out_map[ys[sub], xs[sub]] = new_lbl
    return out_map, _oklab_to_srgb_uint8(centers[1:2]), True


def _load_default_provider() -> OnnxHybridProvider | None:
    model_path = Path("models/kurva_v3/backbone_fp32.onnx")
    if model_path.exists():
        return OnnxHybridProvider(model_path=model_path)
    return None


def _compute_delta_e(oklab_ref: np.ndarray, recon_srgb: np.ndarray) -> np.ndarray:
    oklab_rec = _srgb_to_oklab(_to_srgb_float(recon_srgb))
    return np.linalg.norm(oklab_ref - oklab_rec, axis=-1).astype(np.float32)


def run_planar_neural_refinement(
    image_srgb: np.ndarray,
    rasterize_fn: Callable[[str, int, int], np.ndarray],
    *,
    provider: OnnxHybridProvider | None = None,
    budget_ms: float = 2500.0,
    saliency_threshold: float = 0.05,
    max_iters: int = 2,
    profile: ProfileName = "auto",
    profile_config: VectorProfileConfig | None = None,
    max_colors: int = 0,
    num_colors: int = 0,
    min_area_px: int | None = None,
    corner_angle_deg: float | None = None,
    bezier_tolerance_px: float | None = None,
    export_config: SvgExportConfig | None = None,
) -> PlanarRefinementResult:
    """Run profile-routed Oklab quantization, planar graph + G1 smoothing, and refinement."""
    rgb_f = _to_srgb_float(image_srgb)
    oklab = _srgb_to_oklab(rgb_f)
    h, w, _ = rgb_f.shape
    k_req = max_colors if max_colors > 0 else num_colors
    routing: ProfileRoutingResult | None = None
    if profile_config is None:
        routing = SmartProfileRouter().route(image_srgb, profile=profile)
        resolved_cfg = resolve_profile_config(
            routing,
            overrides={
                "max_colors": k_req if k_req > 0 else None,
                "min_area_px": min_area_px if (min_area_px and min_area_px > 0) else None,
                "corner_angle_deg": corner_angle_deg,
                "bezier_tolerance_px": bezier_tolerance_px,
            },
        )
    else:
        resolved_cfg = profile_config

    q_res = quantize_oklab_regions(
        image_srgb,
        max_colors=k_req,
        min_area_px=resolved_cfg.min_area_px,
        profile_config=resolved_cfg,
    )
    label_map = q_res.label_map
    palette_list = [tuple(int(c) for c in row) for row in q_res.palette_srgb]
    alpha_field = q_res.alpha_field

    governor = AnytimeBudgetGovernor(budget_ms=budget_ms)
    governor.start()
    prov = provider if provider is not None else _load_default_provider()
    field: np.ndarray | None = None
    active_tiles = 0
    skipped_tiles = 0
    total_tiles = 0
    if prov is not None:
        tiler = DualResolutionSparseTiler(
            prov, tile_size=256, overlap=32, saliency_threshold=saliency_threshold
        )
        tiling = tiler.run((rgb_f * 255.0).astype(np.uint8), budget_governor=governor)
        field = tiling.field
        active_tiles = tiling.active_tiles
        skipped_tiles = tiling.skipped_tiles
        total_tiles = tiling.total_tiles

    cfg = export_config or SvgExportConfig()
    mean_hist: list[float] = []
    p95_hist: list[float] = []
    iters_run = 0

    palette_arr = np.array(palette_list, dtype=np.uint8)
    graph = build_planar_graph(label_map, palette_arr)
    snapped = fit_planar_graph_curves(
        graph,
        field,
        alpha_field=alpha_field,
        oklab_L=oklab[..., 0],
        corner_angle_deg=resolved_cfg.corner_angle_deg,
        bezier_tolerance_px=resolved_cfg.bezier_tolerance_px,
        allow_primitive_snap=resolved_cfg.allow_primitive_snap,
    )
    svg = export_planar_svg(graph, cfg)
    recon = rasterize_fn(svg, w, h)
    de_map = _compute_delta_e(oklab, recon)
    mean_hist.append(float(np.mean(de_map)))
    p95_hist.append(float(np.percentile(de_map, 95)))

    for _ in range(max_iters):
        if governor.is_budget_exhausted():
            break
        next_map, extra_color, did_split = _split_worst_face(
            label_map, graph, de_map, oklab, min_area_px=resolved_cfg.min_area_px
        )
        if not did_split:
            break
        iters_run += 1
        label_map = next_map
        palette_list.append(tuple(int(c) for c in extra_color[0]))
        palette_arr = np.array(palette_list, dtype=np.uint8)
        graph = build_planar_graph(label_map, palette_arr)
        snapped = fit_planar_graph_curves(
            graph,
            field,
            alpha_field=alpha_field,
            oklab_L=oklab[..., 0],
            corner_angle_deg=resolved_cfg.corner_angle_deg,
            bezier_tolerance_px=resolved_cfg.bezier_tolerance_px,
            allow_primitive_snap=resolved_cfg.allow_primitive_snap,
        )
        svg = export_planar_svg(graph, cfg)
        recon = rasterize_fn(svg, w, h)
        de_map = _compute_delta_e(oklab, recon)
        mean_hist.append(float(np.mean(de_map)))
        p95_hist.append(float(np.percentile(de_map, 95)))

    return PlanarRefinementResult(
        graph=graph,
        svg=svg,
        reconstruction_srgb=recon,
        delta_e_map=de_map,
        mean_delta_e_history=mean_hist,
        p95_delta_e_history=p95_hist,
        iterations_run=iters_run,
        active_tiles=active_tiles,
        skipped_tiles=skipped_tiles,
        total_tiles=total_tiles,
        mode=q_res.mode,
        snapped_primitives=snapped,
        routing=routing,
        profile_config=resolved_cfg,
    )
