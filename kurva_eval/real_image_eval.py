"""Closed-loop real-image A/B evaluation: baseline vs planar Oklab + ONNX hybrid."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import resvg_py
from PIL import Image

from kurva_core.export.svg_planar_exporter import SvgExportConfig, count_planar_segments
from kurva_core.inference.neural_boundary_refiner import run_planar_neural_refinement
from kurva_core.inference.onnx_provider import OnnxHybridProvider
from kurva_core.pipeline import PipelineConfig, vectorize_pure_geometry
from kurva_eval.ab_visuals import compute_delta_e_stats, save_delta_e_comparison


def load_srgb_image(image_path: str | Path) -> np.ndarray:
    """Load PNG/JPG/WEBP raster as uint8 RGB (H, W, 3) composited over white."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def rasterize_svg_resvg(svg_text: str, width: int, height: int) -> np.ndarray:
    """Rasterize an SVG string to uint8 RGB (H, W, 3) via resvg."""
    png_bytes = resvg_py.svg_to_bytes(svg_text, width=int(width), height=int(height))
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _count_svg_paths(svg_text: str) -> int:
    return svg_text.count("<path ")


def run_ab_evaluation(
    image_path: str | Path,
    out_dir: str | Path = "eval_output",
    *,
    budget_ms: float = 2500.0,
    saliency_threshold: float = 0.05,
    max_iters: int = 2,
    micro_stroke_width: float = 0.35,
    num_colors: int = 0,
    provider: OnnxHybridProvider | None = None,
) -> dict[str, Any]:
    """Run closed-loop A/B vectorization on a real raster image and save artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    image_srgb = load_srgb_image(image_path)
    h, w = image_srgb.shape[:2]

    # Path A: Baseline (No ONNX)
    t0 = time.perf_counter()
    base_res = vectorize_pure_geometry(image_srgb, PipelineConfig())
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_render = rasterize_svg_resvg(base_res.svg, w, h)
    base_de_map, base_mean_de, base_p95_de = compute_delta_e_stats(image_srgb, base_render)
    base_prims = base_res.num_primitives
    (out_path / "baseline.svg").write_text(base_res.svg, encoding="utf-8")
    Image.fromarray(base_render).save(out_path / "baseline_render.png")

    # Path B: Planar Oklab + ONNX Sub-Pixel Refinement
    if provider is None:
        provider = OnnxHybridProvider(
            model_path=Path("models/kurva_v3/backbone_fp32.onnx"),
            manifest_path=Path("models/kurva_v3/manifest.json"),
        )
    export_cfg = SvgExportConfig(micro_stroke_width=micro_stroke_width)
    t1 = time.perf_counter()
    hyb_res = run_planar_neural_refinement(
        image_srgb,
        rasterize_svg_resvg,
        provider=provider,
        budget_ms=budget_ms,
        saliency_threshold=saliency_threshold,
        max_iters=max_iters,
        num_colors=num_colors,
        export_config=export_cfg,
    )
    hyb_ms = (time.perf_counter() - t1) * 1000.0
    hyb_render = hyb_res.reconstruction_srgb
    hyb_de_map = hyb_res.delta_e_map
    hyb_mean_de = float(np.mean(hyb_de_map))
    hyb_p95_de = float(np.percentile(hyb_de_map, 95))
    hyb_segments = count_planar_segments(hyb_res.graph)

    (out_path / "hybrid_v3.svg").write_text(hyb_res.svg, encoding="utf-8")
    Image.fromarray(hyb_render).save(out_path / "hybrid_v3_render.png")
    save_delta_e_comparison(base_de_map, hyb_de_map, out_path / "delta_e_comparison.png")

    skip_ratio = (
        float(hyb_res.skipped_tiles) / float(hyb_res.total_tiles)
        if hyb_res.total_tiles > 0
        else 0.0
    )
    metrics: dict[str, Any] = {
        "image": str(image_path),
        "dimensions": {"width": int(w), "height": int(h)},
        "config": {
            "budget_ms": float(budget_ms),
            "saliency_threshold": float(saliency_threshold),
            "max_iters": int(max_iters),
            "micro_stroke_width": float(micro_stroke_width),
            "num_colors": int(num_colors),
        },
        "baseline": {
            "mean_delta_e_ok": base_mean_de,
            "p95_delta_e_ok": base_p95_de,
            "segments": int(base_prims),
            "face_count": int(base_res.num_faces),
            "path_count": _count_svg_paths(base_res.svg),
            "wall_clock_ms": round(base_ms, 2),
        },
        "hybrid_v3": {
            "mean_delta_e_ok": hyb_mean_de,
            "p95_delta_e_ok": hyb_p95_de,
            "segments": int(hyb_segments),
            "face_count": int(len(hyb_res.graph.faces)),
            "path_count": _count_svg_paths(hyb_res.svg),
            "active_tiles": int(hyb_res.active_tiles),
            "skipped_tiles": int(hyb_res.skipped_tiles),
            "total_tiles": int(hyb_res.total_tiles),
            "tile_skip_ratio": round(skip_ratio, 4),
            "iterations_run": int(hyb_res.iterations_run),
            "mode": hyb_res.mode,
            "snapped_primitives": int(hyb_res.snapped_primitives),
            "wall_clock_ms": round(hyb_ms, 2),
            "mean_delta_e_history": hyb_res.mean_delta_e_history,
        },
        "delta": {
            "mean_delta_e_improvement": round(base_mean_de - hyb_mean_de, 6),
            "p95_delta_e_improvement": round(base_p95_de - hyb_p95_de, 6),
            "segment_diff": int(hyb_segments - base_prims),
            "latency_diff_ms": round(hyb_ms - base_ms, 2),
        },
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
