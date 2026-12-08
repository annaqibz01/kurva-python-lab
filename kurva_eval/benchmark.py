"""Kurva-Bench v3 5-strata manifest schema and benchmark runner CLI."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from enum import StrEnum
from pathlib import Path
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION
from kurva_eval.metrics import evaluate_svg_pair


class StratumId(StrEnum):
    """Five evaluation strata of Kurva-Bench v3."""

    A_CLEAN_LOGOS = "A_clean_logos"
    B_FINE_TYPOGRAPHY = "B_fine_typography"
    C_COMPLEX_GRADIENTS = "C_complex_gradients"
    D_SCANS_JPEG = "D_scans_jpeg"
    E_SKETCHES_LINEART = "E_sketches_lineart"


class BenchmarkSample(BaseModel):
    """Single benchmark sample entry in Kurva-Bench v3."""

    sample_id: str
    stratum: StratumId
    image_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    reference_svg_path: str | None = None


class BenchmarkManifest(BaseModel):
    """Manifest describing a Kurva-Bench v3 evaluation suite."""

    suite_name: str = "kurva-bench-v3"
    schema_version: str = FEATURE_SCHEMA_VERSION
    samples: list[BenchmarkSample]


class StratumScore(BaseModel):
    """Aggregated evaluation metrics for one benchmark stratum."""

    stratum: StratumId
    num_samples: int
    mean_ciede2000: float
    mean_primitives: float
    mean_numeric_params: float
    mean_latency_ms: float


class BenchmarkScoreboard(BaseModel):
    """Serialized benchmark result across all strata."""

    suite_name: str
    provider_name: str
    schema_version: str
    strata: list[StratumScore]


SvgProvider = Callable[[BenchmarkSample], str]


def make_cli_provider(binary_path: str) -> SvgProvider:
    """Create a provider invoking an external frozen binary (e.g. v1.1.0, v2.7.0)."""

    def _run(sample: BenchmarkSample) -> str:
        proc = subprocess.run(
            [binary_path, sample.image_path],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout

    return _run


def run_benchmark(
    manifest: BenchmarkManifest,
    provider_name: str,
    provider: SvgProvider,
    image_loader: Callable[[str], np.ndarray],
) -> BenchmarkScoreboard:
    """Run all manifest samples against a provider and aggregate per-stratum metrics."""
    buckets: dict[StratumId, list[dict[str, float | int]]] = {s: [] for s in StratumId}
    for sample in manifest.samples:
        ref_srgb = image_loader(sample.image_path)
        t0 = time.perf_counter()
        svg_text = provider(sample)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_svg_pair(ref_srgb, svg_text)
        metrics["latency_ms"] = latency_ms
        buckets[sample.stratum].append(metrics)

    strata_scores: list[StratumScore] = []
    for stratum, rows in buckets.items():
        if not rows:
            continue
        n = len(rows)
        strata_scores.append(
            StratumScore(
                stratum=stratum,
                num_samples=n,
                mean_ciede2000=sum(float(r["ciede2000_mean"]) for r in rows) / n,
                mean_primitives=sum(float(r["total_primitives"]) for r in rows) / n,
                mean_numeric_params=sum(float(r["numeric_params"]) for r in rows) / n,
                mean_latency_ms=sum(float(r["latency_ms"]) for r in rows) / n,
            )
        )
    return BenchmarkScoreboard(
        suite_name=manifest.suite_name,
        provider_name=provider_name,
        schema_version=manifest.schema_version,
        strata=strata_scores,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for frozen-binary Kurva-Bench v3 evaluation."""
    parser = argparse.ArgumentParser(description="Run Kurva-Bench v3 evaluation.")
    parser.add_argument("--manifest", required=True, help="Path to manifest JSON.")
    parser.add_argument("--binary", required=True, help="Path to frozen binary.")
    parser.add_argument("--provider-name", required=True, help="Label for scoreboard.")
    parser.add_argument("--output", required=True, help="Output scoreboard JSON path.")
    args = parser.parse_args(argv)

    manifest = BenchmarkManifest.model_validate_json(Path(args.manifest).read_text("utf-8"))
    provider = make_cli_provider(args.binary)

    def _load_raw(path: str) -> np.ndarray:
        return np.load(path)

    board = run_benchmark(manifest, args.provider_name, provider, _load_raw)
    Path(args.output).write_text(json.dumps(board.model_dump(), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
