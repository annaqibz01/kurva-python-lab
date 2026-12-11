"""CLI entrypoint for closed-loop real-image A/B vectorization evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kurva_eval.real_image_eval import run_ab_evaluation


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for real-image A/B evaluation."""
    parser = argparse.ArgumentParser(
        description="Closed-loop A/B vectorization evaluation (Baseline vs Hybrid Kurva v3)."
    )
    parser.add_argument("--image", required=True, help="Path to input PNG/JPG/WEBP raster image.")
    parser.add_argument(
        "--out-dir",
        default="eval_output",
        help="Directory for SVG, PNG render, heatmap, and metrics.json artifacts.",
    )
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=2500.0,
        help="Anytime budget in milliseconds for Phase 4 tiling and refinement.",
    )
    parser.add_argument(
        "--saliency-threshold",
        type=float,
        default=0.05,
        help="Coarse saliency threshold for sparse tile skipping.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=2,
        help="Maximum closed-loop Oklab residual refinement iterations.",
    )
    parser.add_argument(
        "--micro-stroke",
        type=float,
        default=0.35,
        help="Micro-stroke width for anti-aliasing seam suppression (default 0.35).",
    )
    parser.add_argument(
        "--no-stroke",
        action="store_true",
        help="Disable micro-stroke (sets micro_stroke_width=0.0 for stroke='none').",
    )
    parser.add_argument(
        "--num-colors",
        type=int,
        default=0,
        help="Target palette color count (0 for automatic adaptive selection).",
    )
    return parser


def format_summary_table(metrics: dict) -> str:
    """Format a clean ASCII comparison table for stdout."""
    b = metrics["baseline"]
    h = metrics["hybrid_v3"]
    d = metrics["delta"]
    dims = metrics["dimensions"]
    rows = [
        ("Metric", "Baseline", "Hybrid v3", "Delta"),
        ("-" * 24, "-" * 12, "-" * 12, "-" * 12),
        (
            "Mean Oklab Delta-E",
            f"{b['mean_delta_e_ok']:.5f}",
            f"{h['mean_delta_e_ok']:.5f}",
            f"{d['mean_delta_e_improvement']:+.5f}",
        ),
        (
            "P95 Oklab Delta-E",
            f"{b['p95_delta_e_ok']:.5f}",
            f"{h['p95_delta_e_ok']:.5f}",
            f"{d['p95_delta_e_improvement']:+.5f}",
        ),
        (
            "Face Count",
            f"{b['face_count']}",
            f"{h['face_count']}",
            f"{h['face_count'] - b['face_count']:+d}",
        ),
        (
            "Path Count",
            f"{b['path_count']}",
            f"{h['path_count']}",
            f"{h['path_count'] - b['path_count']:+d}",
        ),
        ("Segments", f"{b['segments']}", f"{h['segments']}", f"{d['segment_diff']:+d}"),
        (
            "Wall-Clock (ms)",
            f"{b['wall_clock_ms']:.2f}",
            f"{h['wall_clock_ms']:.2f}",
            f"{d['latency_diff_ms']:+.2f}",
        ),
        (
            "Tiles (active/skip/tot)",
            "n/a",
            f"{h['active_tiles']}/{h['skipped_tiles']}/{h['total_tiles']}",
            f"skip={h['tile_skip_ratio']:.1%}",
        ),
    ]
    header = f"Image: {metrics['image']} ({dims['width']}x{dims['height']}, mode={h['mode']})"
    lines = [header, "=" * len(header)]
    for col0, col1, col2, col3 in rows:
        lines.append(f"{col0:<24} | {col1:>12} | {col2:>12} | {col3:>12}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    micro_stroke = 0.0 if args.no_stroke else float(args.micro_stroke)
    metrics = run_ab_evaluation(
        args.image,
        out_dir=args.out_dir,
        budget_ms=args.budget_ms,
        saliency_threshold=args.saliency_threshold,
        max_iters=args.max_iters,
        micro_stroke_width=micro_stroke,
        num_colors=args.num_colors,
    )
    print(format_summary_table(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
