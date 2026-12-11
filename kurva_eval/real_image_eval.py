"""Closed-loop real image A/B evaluation: baseline vs planar Oklab + ONNX v3."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import resvg_py
from PIL import Image

from kurva_core.export.svg_planar_exporter import SvgExportConfig, count_planar_segments
from kurva_core.inference.neural_boundary_refiner import run_planar_neural_refinement
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.inference.profile_presets import ProfileName
from kurva_core.pipeline import vectorize_pure_geometry
from kurva_eval.ab_visuals import compute_delta_e_stats, save_delta_e_comparison


def load_srgb_image(image_path: str | Path) -> np.ndarray:
    """Load PNG/JPG/WEBP image as uint8 RGB array (H, W, 3)."""
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def rasterize_svg_resvg(svg_text: str, width: int, height: int) -> np.ndarray:
    """Rasterize SVG string to uint8 RGB array (H, W, 3) via resvg_py."""
    png_bytes = resvg_py.svg_to_bytes(svg_text, width=int(width), height=int(height))
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32)
    comp = rgb * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _count_svg_paths(svg_text: str) -> int:
    return len(re.findall(r"<path\b", svg_text))


def run_ab_evaluation(
    image_path: str | Path,
    out_dir: str | Path = "eval_output",
    *,
    budget_ms: float = 2500.0,
    saliency_threshold: float = 0.05,
    max_iters: int = 2,
    profile: ProfileName = "auto",
    micro_stroke_width: float = 0.35,
    max_colors: int = 0,
    num_colors: int = 0,
    min_area_px: int | None = None,
    corner_angle_deg: float | None = None,
    bezier_tolerance_px: float | None = None,
    psf_sigma: float | None = None,
    elastica_weight: float | None = None,
    provider: OnnxHybridProvider | None = None,
) -> dict[str, Any]:
    """Run closed-loop A/B evaluation on a real raster image and write artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_srgb = load_srgb_image(image_path)
    h, w, _ = target_srgb.shape
    k_req = max_colors if max_colors > 0 else num_colors

    # Path A: Baseline (no ONNX)
    t0 = time.perf_counter()
    base_res = vectorize_pure_geometry(target_srgb, mode="watertight_stacked")
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_svg = base_res.svg
    base_render = rasterize_svg_resvg(base_svg, w, h)
    base_de_map, base_mean_de, base_p95_de = compute_delta_e_stats(target_srgb, base_render)
    base_segments = int(base_res.num_primitives)
    base_faces = int(base_res.num_faces)
    base_paths = _count_svg_paths(base_svg)

    (out_path / "baseline.svg").write_text(base_svg, encoding="utf-8")
    Image.fromarray(base_render).save(out_path / "baseline_render.png")

    # Path B: Hybrid Kurva v3 (plateau Oklab planar graph + 3-layer G1 smoother + ONNX)
    t1 = time.perf_counter()
    hybrid_res = run_planar_neural_refinement(
        target_srgb,
        rasterize_svg_resvg,
        provider=provider,
        budget_ms=budget_ms,
        saliency_threshold=saliency_threshold,
        max_iters=max_iters,
        profile=profile,
        max_colors=k_req,
        min_area_px=min_area_px,
        corner_angle_deg=corner_angle_deg,
        bezier_tolerance_px=bezier_tolerance_px,
        psf_sigma=psf_sigma,
        elastica_weight=elastica_weight,
        export_config=SvgExportConfig(micro_stroke_width=micro_stroke_width),
    )
    hybrid_ms = (time.perf_counter() - t1) * 1000.0
    hybrid_svg = hybrid_res.svg
    hybrid_render = hybrid_res.reconstruction_srgb
    hybrid_de_map, hybrid_mean_de, hybrid_p95_de = compute_delta_e_stats(
        target_srgb, hybrid_render
    )
    hybrid_segments = count_planar_segments(hybrid_res.graph)
    hybrid_faces = len(hybrid_res.graph.faces)
    hybrid_paths = _count_svg_paths(hybrid_svg)

    (out_path / "hybrid_v3.svg").write_text(hybrid_svg, encoding="utf-8")
    Image.fromarray(hybrid_render).save(out_path / "hybrid_v3_render.png")
    save_delta_e_comparison(base_de_map, hybrid_de_map, out_path / "delta_e_comparison.png")

    total_tiles = hybrid_res.total_tiles
    skip_ratio = (hybrid_res.skipped_tiles / total_tiles) if total_tiles > 0 else 0.0
    routing = hybrid_res.routing
    prof_cfg = hybrid_res.profile_config
    routing_dict: dict[str, Any] = (
        {
            "selected_profile": routing.selected_profile,
            "source": routing.source,
            "confidence": round(routing.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in routing.probabilities.items()},
            "forensics": routing.forensics,
        }
        if routing is not None
        else {"selected_profile": hybrid_res.mode, "source": "custom", "confidence": 1.0}
    )

    metrics: dict[str, Any] = {
        "image": str(image_path),
        "dimensions": {"width": w, "height": h},
        "routing": routing_dict,
        "config": {
            "budget_ms": budget_ms,
            "saliency_threshold": saliency_threshold,
            "max_iters": max_iters,
            "profile": profile,
            "micro_stroke_width": micro_stroke_width,
            "max_colors": prof_cfg.max_colors if prof_cfg is not None else k_req,
            "min_area_px": prof_cfg.min_area_px if prof_cfg is not None else min_area_px,
            "corner_angle_deg": (
                prof_cfg.corner_angle_deg if prof_cfg is not None else corner_angle_deg
            ),
            "bezier_tolerance_px": (
                prof_cfg.bezier_tolerance_px if prof_cfg is not None else bezier_tolerance_px
            ),
        },
        "baseline": {
            "mean_delta_e_ok": round(base_mean_de, 6),
            "p95_delta_e_ok": round(base_p95_de, 6),
            "segments": base_segments,
            "face_count": base_faces,
            "path_count": base_paths,
            "wall_clock_ms": round(base_ms, 2),
        },
        "hybrid_v3": {
            "mean_delta_e_ok": round(hybrid_mean_de, 6),
            "p95_delta_e_ok": round(hybrid_p95_de, 6),
            "segments": hybrid_segments,
            "face_count": hybrid_faces,
            "path_count": hybrid_paths,
            "active_tiles": hybrid_res.active_tiles,
            "skipped_tiles": hybrid_res.skipped_tiles,
            "total_tiles": total_tiles,
            "tile_skip_ratio": round(skip_ratio, 4),
            "iterations_run": hybrid_res.iterations_run,
            "mode": hybrid_res.mode,
            "snapped_primitives": hybrid_res.snapped_primitives,
            "wall_clock_ms": round(hybrid_ms, 2),
            "mean_delta_e_history": [round(x, 6) for x in hybrid_res.mean_delta_e_history],
        },
        "delta": {
            "mean_delta_e_improvement": round(base_mean_de - hybrid_mean_de, 6),
            "p95_delta_e_improvement": round(base_p95_de - hybrid_p95_de, 6),
            "segment_diff": hybrid_segments - base_segments,
            "latency_diff_ms": round(hybrid_ms - base_ms, 2),
        },
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
