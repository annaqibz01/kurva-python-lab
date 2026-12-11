"""ONNX sub-pixel boundary guidance and closed-loop Oklab planar refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from kurva_core.color.spaces import (
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_rgb,
    srgb_to_linear,
)
from kurva_core.export.svg_planar_exporter import SvgExportConfig, export_planar_svg
from kurva_core.inference.budget_governor import AnytimeBudgetGovernor
from kurva_core.inference.edge_curve_fitter import (
    bilinear_sample,
    find_corners,
    fit_subchain,
    smooth_chain,
)
from kurva_core.inference.oklab_quantizer import _absorb_speckles, quantize_oklab_regions
from kurva_core.inference.oklab_refiner import compute_oklab_delta_e_map
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.inference.sparse_tiling import DualResolutionSparseTiler
from kurva_core.topology.planar_graph import PlanarGraph, build_planar_graph


@dataclass(frozen=True)
class PlanarRefinementResult:
    """Output of deterministic planar graph + ONNX sub-pixel refinement."""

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


def fit_planar_graph_curves(graph: PlanarGraph, field: np.ndarray | None) -> int:
    """Fit Bezier curves and strict analytic primitives on every SharedEdge."""
    snapped = 0
    for edge in graph.edges:
        pts = edge.points
        sampled = bilinear_sample(field, pts) if field is not None else None
        corners = find_corners(pts, sampled)
        smooth = smooth_chain(pts, corners, sampled, graph.width, graph.height)
        prims: list[object] = []
        for idx in range(len(corners) - 1):
            sub = smooth[corners[idx] : corners[idx + 1] + 1]
            segs, s_cnt = fit_subchain(sub)
            prims.extend(segs)
            snapped += s_cnt
        edge.primitives = prims
    return snapped


def _split_worst_face(
    label_map: np.ndarray,
    graph: PlanarGraph,
    delta_e_map: np.ndarray,
    oklab: np.ndarray,
    min_area_px: int = 6,
    error_thresh: float = 0.012,
) -> tuple[np.ndarray, np.ndarray, bool]:
    best_fid, best_err = -1, error_thresh
    for face in graph.faces:
        if face.area_px < max(16, 2 * min_area_px):
            continue
        mean_de = float(np.mean(delta_e_map[graph.face_id_map == face.face_id]))
        if mean_de > best_err:
            best_err = mean_de
            best_fid = face.face_id
    if best_fid < 0:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    mask = graph.face_id_map == best_fid
    pix = oklab[mask]
    centered = pix - np.mean(pix, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    sub = ((centered @ vt[0]) >= 0.0).astype(np.int32)
    new_lbl = int(np.max(label_map)) + 1
    out = label_map.copy()
    ys, xs = np.where(mask)
    out[ys[sub == 1], xs[sub == 1]] = new_lbl
    out = _absorb_speckles(out, min_area_px)
    uniq, compact = np.unique(out, return_inverse=True)
    compact_map = compact.reshape(out.shape).astype(np.int32)
    ok_means = np.stack(
        [np.mean(oklab[compact_map == i], axis=0) for i in range(uniq.size)], axis=0
    )
    lin = oklab_to_linear_rgb(ok_means.astype(np.float32))
    palette = np.round(np.clip(linear_to_srgb(lin), 0.0, 1.0) * 255.0).astype(np.uint8)
    return compact_map, palette, True


def run_planar_neural_refinement(
    image_srgb: np.ndarray,
    rasterize_fn: Callable[[str, int, int], np.ndarray],
    *,
    provider: OnnxHybridProvider | None = None,
    budget_ms: float = 2500.0,
    saliency_threshold: float = 0.05,
    max_iters: int = 2,
    num_colors: int = 0,
    export_config: SvgExportConfig | None = None,
) -> PlanarRefinementResult:
    """Run deterministic Oklab planar graph + ONNX sub-pixel + closed-loop refinement."""
    qres = quantize_oklab_regions(image_srgb, num_colors=num_colors)
    label_map, palette = qres.label_map, qres.palette_srgb
    srgb_f = image_srgb.astype(np.float32) / 255.0 if image_srgb.dtype == np.uint8 else image_srgb
    oklab = linear_rgb_to_oklab(srgb_to_linear(np.clip(srgb_f, 0.0, 1.0))).astype(np.float32)

    governor = AnytimeBudgetGovernor(budget_ms=budget_ms)
    governor.start()
    field: np.ndarray | None = None
    active_tiles, skipped_tiles, total_tiles = 0, 0, 0
    if provider is not None:
        tiler = DualResolutionSparseTiler(provider, saliency_threshold=saliency_threshold)
        tiling = tiler.run(image_srgb, budget_governor=governor)
        field = tiling.field
        active_tiles, skipped_tiles, total_tiles = (
            tiling.active_tiles,
            tiling.skipped_tiles,
            tiling.total_tiles,
        )

    h, w = image_srgb.shape[:2]
    cfg = export_config or SvgExportConfig()
    mean_hist: list[float] = []
    p95_hist: list[float] = []
    iters_run = 0

    graph = build_planar_graph(label_map, palette)
    snapped = fit_planar_graph_curves(graph, field)
    svg = export_planar_svg(graph, cfg)
    recon = rasterize_fn(svg, w, h)
    delta_e_map = compute_oklab_delta_e_map(image_srgb, recon)
    mean_hist.append(float(np.mean(delta_e_map)))
    p95_hist.append(float(np.percentile(delta_e_map, 95)))

    for _ in range(max(0, max_iters)):
        if governor.is_budget_exhausted():
            break
        nxt_labels, nxt_palette, changed = _split_worst_face(label_map, graph, delta_e_map, oklab)
        if not changed:
            break
        label_map, palette = nxt_labels, nxt_palette
        graph = build_planar_graph(label_map, palette)
        snapped = fit_planar_graph_curves(graph, field)
        svg = export_planar_svg(graph, cfg)
        recon = rasterize_fn(svg, w, h)
        delta_e_map = compute_oklab_delta_e_map(image_srgb, recon)
        mean_hist.append(float(np.mean(delta_e_map)))
        p95_hist.append(float(np.percentile(delta_e_map, 95)))
        iters_run += 1

    return PlanarRefinementResult(
        graph=graph,
        svg=svg,
        reconstruction_srgb=recon,
        delta_e_map=delta_e_map,
        mean_delta_e_history=mean_hist,
        p95_delta_e_history=p95_hist,
        iterations_run=iters_run,
        active_tiles=active_tiles,
        skipped_tiles=skipped_tiles,
        total_tiles=total_tiles,
        mode=qres.mode,
        snapped_primitives=snapped,
    )
