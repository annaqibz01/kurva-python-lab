"""Closed-loop real image A/B evaluation CLI (Baseline vs Hybrid Kurva v3)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kurva_eval.real_image_eval import run_ab_evaluation


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for real image A/B evaluation."""
    parser = argparse.ArgumentParser(
        description="Run closed-loop A/B vectorization evaluation on a real raster image."
    )
    parser.add_argument("--image", required=True, help="Path to input PNG, JPG, or WEBP image.")
    parser.add_argument(
        "--out-dir", default="eval_output", help="Output directory for SVG, PNG, and metrics."
    )
    parser.add_argument(
        "--budget-ms", type=float, default=2500.0, help="Anytime budget in milliseconds."
    )
    parser.add_argument(
        "--saliency-threshold",
        type=float,
        default=0.05,
        help="Minimum tile saliency threshold for ONNX refinement.",
    )
    parser.add_argument(
        "--max-iters", type=int, default=2, help="Maximum closed-loop refinement iterations."
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "logo", "line_art", "illustration", "photo"),
        default="auto",
        help="Vectorization profile preset or 'auto' for smart routing.",
    )
    parser.add_argument(
        "--max-colors",
        "--num-colors",
        type=int,
        default=0,
        dest="max_colors",
        help="Override core color count (0 = profile default).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=None,
        help="Override minimum connected region area in pixels.",
    )
    parser.add_argument(
        "--corner-angle",
        type=float,
        default=None,
        help="Override interior corner angle threshold in degrees.",
    )
    parser.add_argument(
        "--bezier-tol",
        type=float,
        default=None,
        help="Override sub-pixel cubic Bezier fitting tolerance in pixels.",
    )
    parser.add_argument(
        "--psf-sigma",
        type=float,
        default=None,
        help="Override Gaussian PSF blur sigma in pixels.",
    )
    parser.add_argument(
        "--elastica-weight",
        type=float,
        default=None,
        help="Override elastica curvature penalty lambda1.",
    )
    parser.add_argument(
        "--micro-stroke",
        type=float,
        default=0.35,
        help="Same-color anti-seam micro-stroke width in SVG units.",
    )
    parser.add_argument(
        "--no-stroke",
        action="store_true",
        help="Disable micro-stroke (emit stroke='none' for cut-ready paths).",
    )
    return parser


def _row(label: str, b_val: str, h_val: str, d_val: str) -> str:
    return f"{label:<24} | {b_val:>14} | {h_val:>14} | {d_val:>16}"


def format_summary_table(metrics: dict) -> str:
    """Render a clean ASCII comparison table for stdout."""
    base = metrics["baseline"]
    hyb = metrics["hybrid_v3"]
    delta = metrics["delta"]
    dims = metrics["dimensions"]
    cfg = metrics["config"]
    name = Path(metrics["image"]).name
    routing = metrics.get("routing", {})
    prof_label = routing.get("selected_profile", hyb["mode"])
    prof_conf = routing.get("confidence", 1.0)
    prof_src = routing.get("source", "auto")
    lines = [
        f"Real Image A/B Evaluation: {name} ({dims['width']}x{dims['height']})",
        f"Profile: {prof_label} ({prof_src}, conf={prof_conf:.2f}) | "
        f"Micro-stroke: {cfg['micro_stroke_width']:.2f} | Max-colors: {cfg['max_colors']}",
        "-" * 78,
        _row("Metric", "Baseline", "Hybrid v3", "Delta"),
        "-" * 78,
        _row(
            "Mean Oklab Delta-E",
            f"{base['mean_delta_e_ok']:.5f}",
            f"{hyb['mean_delta_e_ok']:.5f}",
            f"{delta['mean_delta_e_improvement']:+.5f}",
        ),
        _row(
            "P95 Oklab Delta-E",
            f"{base['p95_delta_e_ok']:.5f}",
            f"{hyb['p95_delta_e_ok']:.5f}",
            f"{delta['p95_delta_e_improvement']:+.5f}",
        ),
        _row(
            "Planar Faces",
            f"{base['face_count']}",
            f"{hyb['face_count']}",
            f"{hyb['face_count'] - base['face_count']:+d}",
        ),
        _row(
            "SVG Paths",
            f"{base['path_count']}",
            f"{hyb['path_count']}",
            f"{hyb['path_count'] - base['path_count']:+d}",
        ),
        _row(
            "Bezier Segments",
            f"{base['segments']}",
            f"{hyb['segments']}",
            f"{delta['segment_diff']:+d}",
        ),
        _row(
            "Wall-Clock (ms)",
            f"{base['wall_clock_ms']:.2f}",
            f"{hyb['wall_clock_ms']:.2f}",
            f"{delta['latency_diff_ms']:+.2f}",
        ),
        "-" * 78,
        (
            f"Tiles (active/skipped/total): {hyb['active_tiles']}/"
            f"{hyb['skipped_tiles']}/{hyb['total_tiles']} "
            f"(skip={hyb['tile_skip_ratio'] * 100:.1f}%) | "
            f"Refinement iters: {hyb['iterations_run']} | Snapped: {hyb['snapped_primitives']}"
        ),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    micro_stroke = 0.0 if args.no_stroke else args.micro_stroke
    metrics = run_ab_evaluation(
        args.image,
        out_dir=args.out_dir,
        budget_ms=args.budget_ms,
        saliency_threshold=args.saliency_threshold,
        max_iters=args.max_iters,
        profile=args.profile,
        micro_stroke_width=micro_stroke,
        max_colors=args.max_colors,
        min_area_px=args.min_area,
        corner_angle_deg=args.corner_angle,
        bezier_tolerance_px=args.bezier_tol,
        psf_sigma=args.psf_sigma,
        elastica_weight=args.elastica_weight,
    )
    print(format_summary_table(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
