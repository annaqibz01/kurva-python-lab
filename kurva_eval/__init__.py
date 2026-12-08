"""Kurva-Bench v3 evaluation metrics and frozen-baseline harness."""

from __future__ import annotations

from kurva_eval.benchmark import (
    BenchmarkManifest,
    BenchmarkSample,
    BenchmarkScoreboard,
    StratumId,
    StratumScore,
    run_benchmark,
)
from kurva_eval.metrics import (
    compute_ciede2000_mean,
    count_svg_primitives_and_params,
    evaluate_svg_pair,
    rasterize_svg_resvg,
)

__all__ = [
    "BenchmarkManifest",
    "BenchmarkSample",
    "BenchmarkScoreboard",
    "StratumId",
    "StratumScore",
    "compute_ciede2000_mean",
    "count_svg_primitives_and_params",
    "evaluate_svg_pair",
    "rasterize_svg_resvg",
    "run_benchmark",
]
