"""End-to-end PipelineController with VmController-style per-stage TokenCache."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kurva_core.color.signal import compute_edge_image, compute_signal_image, gaussian_blur_5x5
from kurva_core.color.spaces import downsample_nearest_center, flatten_alpha_background, to_premultiplied_rgba
from kurva_core.inference.oklab_quantizer import PaletteResult, quantize_image_oklab
from kurva_core.inference.profile_presets import EngineParameters, resolve_profile_config
from kurva_core.inference.profile_router import SmartProfileRouter
from kurva_core.serialize.containment import build_containment_dag
from kurva_core.serialize.svg_export import export_graph_svg
from kurva_core.topology.bezier_fitter import CubicBezierSegment, fit_region_beziers
from kurva_core.topology.curve_smoother import smooth_contours
from kurva_core.topology.dcel import BoundaryGraph, trace_boundary_graph
from kurva_core.topology.subpixel_psf_renderer import run_subpixel_deblending
from kurva_core.topology.watershed import segment_pixels_potts

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


@dataclass
class StageTokenCache:
    """Per-stage token cache avoiding redundant upstream recomputation."""

    tokens: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    hits: int = 0

    def get(self, stage: str, token: tuple[Any, ...]) -> Any | None:
        if self.tokens.get(stage) == token:
            self.hits += 1
            return self.artifacts.get(stage)
        return None

    def put(self, stage: str, token: tuple[Any, ...], value: Any) -> None:
        self.tokens[stage] = token
        self.artifacts[stage] = value

    def clear(self) -> None:
        self.tokens.clear()
        self.artifacts.clear()
        self.hits = 0


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for end-to-end vectorization."""

    profile: str | None = None
    quality: int = 1
    custom_s1: float | None = None
    custom_s2: float | None = None
    flatten_alpha: bool = True
    hairline_seam: bool = True
    group_by_color: bool = False
    stat_thresh_final: float | None = None


@dataclass(frozen=True)
class PipelineResult:
    """Complete vectorization result across Stages 0-7."""

    svg: str
    params: EngineParameters
    palette: PaletteResult
    labels: IntArray
    graph: BoundaryGraph
    curves: dict[int, list[CubicBezierSegment]]


def vectorize_image(
    image: NDArray[np.uint8 | np.floating],
    config: PipelineConfig | None = None,
    cache: StageTokenCache | None = None,
) -> PipelineResult:
    """Execute full Stages 0-7 vectorization pipeline with optional StageTokenCache."""
    cfg = PipelineConfig() if config is None else config
    tc = StageTokenCache() if cache is None else cache

    # Stage 0: Premultiplied RGBA, optional flatten, aliased downsample, 5x5 blur, Edge/Signal
    _, premul_f = to_premultiplied_rgba(image)
    if cfg.flatten_alpha:
        premul_f = flatten_alpha_background(premul_f)
    img_f = downsample_nearest_center(premul_f)
    img_sig = (img_f.shape, float(np.sum(img_f)))
    blur_f = gaussian_blur_5x5(img_f)
    edge_img = compute_edge_image(img_f)
    sig_img = compute_signal_image(img_f, blur_f)

    # Stage 1: Profile routing + PaletteFinder
    if cfg.profile is None and cfg.custom_s1 is None and cfg.custom_s2 is None:
        classification = SmartProfileRouter().route(img_f, quality_override=cfg.quality)
        params = classification.preset
    else:
        params = resolve_profile_config(
            profile_name=cfg.profile or "logo_aa",
            quality=cfg.quality,
            custom_s1=cfg.custom_s1,
            custom_s2=cfg.custom_s2,
        )
    if cfg.stat_thresh_final is not None:
        params = replace(params, stat_thresh_final=cfg.stat_thresh_final)

    pal_tok = (img_sig, params.cost_per_color)
    palette = tc.get("palette", pal_tok)
    if palette is None:
        palette = quantize_image_oklab(img_f, cost_per_color=params.cost_per_color)
        tc.put("palette", pal_tok, palette)

    # Stage 2: Potts region merging (photo profiles start from QuadTree blocks)
    is_photo = params.image_type_code in (6, 7, 8)
    seg_tok = (pal_tok, params.lambda_pre, params.lambda_initial, params.lambda_final, params.min_num_pixels, is_photo)
    labels = tc.get("segmentation", seg_tok)
    if labels is None:
        pal_init = None if is_photo else palette.labels
        labels = segment_pixels_potts(img_f, params, palette_labels=pal_init)
        tc.put("segmentation", seg_tok, labels)

    # Stage 3: Sub-pixel de-blending
    push_tok = (seg_tok, params.beach_lambda_f, params.is_anti_aliased)
    deblend = tc.get("push_segmentation", push_tok)
    if deblend is None:
        deblend = run_subpixel_deblending(img_f, labels, params)
        tc.put("push_segmentation", push_tok, deblend)
    clean_labels, seg_means, _ = deblend

    # Stage 4 & Stage 5: Boundary tracing + 3-phase CG contour smoothing
    smooth_tok = (push_tok, params.prior_strengths, params.length_penalty_weights, params.measurement_types)
    graph = tc.get("contour_smoothing", smooth_tok)
    if graph is None:
        graph = trace_boundary_graph(clean_labels, img_f, decimate=True)
        build_containment_dag(graph)
        graph = smooth_contours(graph, img_f, clean_labels, seg_means, params)
        tc.put("contour_smoothing", smooth_tok, graph)

    # Stage 6: Bezier fitting
    bez_tok = (smooth_tok, params.stat_thresh_initial, params.stat_thresh_final, params.bezier_max_iterations)
    curves = tc.get("bezier_fitting", bez_tok)
    if curves is None:
        curves = fit_region_beziers(graph, params)
        tc.put("bezier_fitting", bez_tok, curves)

    # Stage 7: Containment + SVG export
    build_containment_dag(graph)
    svg = export_graph_svg(graph, curves, hairline_seam=cfg.hairline_seam, group_by_color=cfg.group_by_color)

    _ = (edge_img, sig_img)
    return PipelineResult(
        svg=svg,
        params=params,
        palette=palette,
        labels=clean_labels,
        graph=graph,
        curves=curves,
    )


def vectorize_pure_geometry(
    image: NDArray[np.uint8 | np.floating],
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Compatibility entrypoint executing the full vectorization pipeline."""
    return vectorize_image(image, config=config)
