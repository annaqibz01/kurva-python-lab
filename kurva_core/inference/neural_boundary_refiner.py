"""ONNX sub-pixel guidance and closed-loop Oklab planar face refinement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kurva_core.export.svg_planar_exporter import SvgExportConfig, export_planar_svg
from kurva_core.inference.budget_governor import AnytimeBudgetGovernor
from kurva_core.inference.face_splitter import split_worst_face
from kurva_core.inference.oklab_quantizer import (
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
from kurva_core.topology.elastica_optimizer import optimize_planar_graph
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
    oklab_image: np.ndarray | None = None,
    profile_name: str = "logo",
    corner_angle_deg: float = 115.0,
    bezier_tolerance_px: float = 0.60,
    allow_primitive_snap: bool = True,
    psf_sigma: float = 0.55,
    elastica_lambda1: float = 0.08,
    elastica_lambda2: float = 0.04,
    corner_penalty_beta: float = 0.025,
    photo_contrast_threshold: float = 0.12,
) -> int:
    """Fit sub-pixel PSF + elastica-optimized G1 Beziers across all SharedEdges."""
    if oklab_image is None:
        h, w = graph.face_id_map.shape
        oklab_image = np.zeros((h, w, 3), dtype=np.float32)
        for face in graph.faces:
            rgb = np.array(face.color_srgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
            oklab_image[graph.face_id_map == face.face_id] = _srgb_to_oklab(rgb)[0, 0]
    return optimize_planar_graph(
        graph,
        oklab_image,
        field=field,
        profile_name=profile_name,
        corner_angle_deg=corner_angle_deg,
        bezier_tolerance_px=bezier_tolerance_px,
        allow_primitive_snap=allow_primitive_snap,
        psf_sigma=psf_sigma,
        elastica_lambda1=elastica_lambda1,
        elastica_lambda2=elastica_lambda2,
        corner_penalty_beta=corner_penalty_beta,
        photo_contrast_threshold=photo_contrast_threshold,
    )


_split_worst_face = split_worst_face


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
    psf_sigma: float | None = None,
    elastica_weight: float | None = None,
    export_config: SvgExportConfig | None = None,
) -> PlanarRefinementResult:
    """Run profile-routed Oklab quantization, PSF+elastica optimization, and refinement."""
    from dataclasses import replace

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
                "psf_sigma": psf_sigma,
                "elastica_lambda1": elastica_weight,
                "elastica_lambda2": 0.5 * elastica_weight if elastica_weight is not None else None,
            },
        )
    else:
        resolved_cfg = profile_config
        if psf_sigma is not None:
            resolved_cfg = replace(resolved_cfg, psf_sigma=psf_sigma)
        if elastica_weight is not None:
            resolved_cfg = replace(
                resolved_cfg,
                elastica_lambda1=elastica_weight,
                elastica_lambda2=0.5 * elastica_weight,
            )

    q_res = quantize_oklab_regions(
        image_srgb,
        max_colors=k_req,
        min_area_px=resolved_cfg.min_area_px,
        profile_config=resolved_cfg,
    )
    label_map = q_res.label_map
    palette_list = [tuple(int(c) for c in row) for row in q_res.palette_srgb]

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

    def _build_and_eval(
        cur_map: np.ndarray,
    ) -> tuple[PlanarGraph, str, np.ndarray, np.ndarray, int]:
        pal_arr = np.array(palette_list, dtype=np.uint8)
        g = build_planar_graph(cur_map, pal_arr)
        sn = fit_planar_graph_curves(
            g,
            field,
            oklab_image=oklab,
            profile_name=resolved_cfg.name,
            corner_angle_deg=resolved_cfg.corner_angle_deg,
            bezier_tolerance_px=resolved_cfg.bezier_tolerance_px,
            allow_primitive_snap=resolved_cfg.allow_primitive_snap,
            psf_sigma=resolved_cfg.psf_sigma,
            elastica_lambda1=resolved_cfg.elastica_lambda1,
            elastica_lambda2=resolved_cfg.elastica_lambda2,
            corner_penalty_beta=resolved_cfg.corner_penalty_beta,
            photo_contrast_threshold=resolved_cfg.photo_contrast_threshold,
        )
        s = export_planar_svg(g, cfg)
        rec = rasterize_fn(s, w, h)
        return g, s, rec, _compute_delta_e(oklab, rec), sn

    graph, svg, recon, de_map, snapped = _build_and_eval(label_map)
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
        graph, svg, recon, de_map, snapped = _build_and_eval(label_map)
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
