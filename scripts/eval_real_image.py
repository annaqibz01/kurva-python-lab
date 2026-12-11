"""Standalone CLI for closed-loop real-image A/B vectorization evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from kurva_eval.real_image_eval import run_ab_evaluation  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the A/B evaluation CLI."""
    parser = argparse.ArgumentParser(
        description="Run closed-loop A/B vectorization (baseline vs Kurva v3 ONNX hybrid)."
    )
    parser.add_argument("--image", required=True, help="Path to input raster (PNG, JPG, WEBP).")
    parser.add_argument(
        "--out-dir",
        default="eval_output",
        help="Directory for SVG, PNG, and metrics.json artifacts (default: eval_output).",
    )
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=2500.0,
        help="Anytime budget governor limit in milliseconds (default: 2500.0).",
    )
    parser.add_argument(
        "--saliency-threshold",
        type=float,
        default=0.05,
        help="Sparse tiler saliency threshold (default: 0.05).",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=2,
        help="Maximum Oklab residual refinement iterations (default: 2).",
    )
    return parser


def format_summary_table(metrics: dict[str, Any]) -> str:
    """Format a clean ASCII comparison table from evaluation metrics."""
    base = metrics["baseline"]
    hyb = metrics["hybrid_v3"]
    delta = metrics["delta"]
    dims = metrics["dimensions"]

    lines = [
        f"Image: {metrics['image']} ({dims['width']}x{dims['height']})",
        "-" * 72,
        f"{'Metric':<28} | {'Baseline':>12} | {'Hybrid v3':>12} | {'Delta':>11}",
        "-" * 72,
        (
            f"{'Mean Oklab Delta-E':<28} | {base['mean_delta_e_ok']:>12.5f} | "
            f"{hyb['mean_delta_e_ok']:>12.5f} | {delta['mean_delta_e_ok_improvement']:>+11.5f}"
        ),
        (
            f"{'P95 Oklab Delta-E':<28} | {base['p95_delta_e_ok']:>12.5f} | "
            f"{hyb['p95_delta_e_ok']:>12.5f} | {delta['p95_delta_e_ok_improvement']:>+11.5f}"
        ),
        (
            f"{'Bezier Segments':<28} | {base['bezier_segments']:>12d} | "
            f"{hyb['bezier_segments']:>12d} | {delta['segment_diff']:>+11d}"
        ),
        (
            f"{'Wall-Clock Time (ms)':<28} | {base['wall_clock_ms']:>12.2f} | "
            f"{hyb['wall_clock_ms']:>12.2f} | {delta['latency_diff_ms']:>+11.2f}"
        ),
        "-" * 72,
        (
            f"Tiles: active={hyb['active_tiles']} skipped={hyb['skipped_tiles']} "
            f"total={hyb['total_tiles']} skip_ratio={hyb['tile_skip_ratio']:.2%} "
            f"refined={hyb['refined_tiles']} iters={hyb['refinement_iters']}"
        ),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    metrics = run_ab_evaluation(
        image_path=args.image,
        out_dir=args.out_dir,
        budget_ms=args.budget_ms,
        saliency_threshold=args.saliency_threshold,
        max_iters=args.max_iters,
    )
    print(format_summary_table(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
