"""Tests for closed-loop real-image A/B evaluation CLI and helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from kurva_core.inference import OnnxHybridProvider
from kurva_eval.real_image_eval import run_ab_evaluation

MODEL_PATH = Path("models/kurva_v3/backbone_fp32.onnx")
CLI_SCRIPT = Path("scripts/eval_real_image.py")


def _make_test_raster(path: Path, size: int = 128) -> Path:
    """Create a 128x128 synthetic geometric PNG raster."""
    img = np.full((size, size, 3), 235, dtype=np.uint8)
    img[20:108, 20:108] = [200, 60, 45]
    img[42:86, 42:86] = [40, 120, 210]
    Image.fromarray(img).save(path)
    return path


def _mock_runner(batch: np.ndarray) -> np.ndarray:
    """Produce a deterministic (N, 11, H, W) perception field for tests."""
    n, _, h, w = batch.shape
    out = np.zeros((n, 11, h, w), dtype=np.float32)
    luma = batch.mean(axis=1)
    gx = np.abs(np.diff(luma, axis=2, prepend=luma[:, :, :1]))
    gy = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1, :]))
    edge = np.clip((gx + gy) * 4.0, 0.0, 1.0)
    out[:, 0] = 1.0 - edge
    out[:, 5] = edge
    return out


def _assert_artifacts(out_dir: Path) -> dict:
    expected = [
        "baseline.svg",
        "hybrid_v3.svg",
        "baseline_render.png",
        "hybrid_v3_render.png",
        "delta_e_comparison.png",
        "metrics.json",
    ]
    for name in expected:
        p = out_dir / name
        assert p.exists(), f"Missing artifact: {p}"
        assert p.stat().st_size > 0, f"Empty artifact: {p}"

    assert "<svg" in (out_dir / "baseline.svg").read_text(encoding="utf-8")
    assert "<svg" in (out_dir / "hybrid_v3.svg").read_text(encoding="utf-8")

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for key in ("baseline", "hybrid_v3", "delta", "dimensions", "config"):
        assert key in metrics
    assert metrics["dimensions"] == {"width": 128, "height": 128}
    assert metrics["baseline"]["wall_clock_ms"] >= 0.0
    assert metrics["hybrid_v3"]["wall_clock_ms"] >= 0.0
    assert metrics["hybrid_v3"]["total_tiles"] >= 1
    return metrics


def test_eval_real_image_mock_runner(tmp_path: Path) -> None:
    """Verify A/B evaluation produces all SVGs, PNGs, and metrics.json with mock runner."""
    img_path = _make_test_raster(tmp_path / "sample.png", size=128)
    out_dir = tmp_path / "out_mock"
    provider = OnnxHybridProvider(
        manifest={"feature_schema_version": "3.1.0", "num_channels": 11},
        runner=_mock_runner,
    )
    metrics = run_ab_evaluation(
        img_path,
        out_dir,
        budget_ms=2500.0,
        saliency_threshold=0.05,
        max_iters=2,
        provider=provider,
    )
    loaded = _assert_artifacts(out_dir)
    assert loaded["baseline"]["mean_delta_e_ok"] == metrics["baseline"]["mean_delta_e_ok"]


def test_eval_real_image_cli_real_weights(tmp_path: Path) -> None:
    """Verify CLI entrypoint end-to-end when real ONNX weights are present."""
    if not MODEL_PATH.exists():
        return
    img_path = _make_test_raster(tmp_path / "sample_real.png", size=128)
    out_dir = tmp_path / "out_real"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--image",
            str(img_path),
            "--out-dir",
            str(out_dir),
            "--budget-ms",
            "2500.0",
            "--saliency-threshold",
            "0.05",
            "--max-iters",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    _assert_artifacts(out_dir)
    assert "Mean Oklab Delta-E" in proc.stdout
    assert "Hybrid v3" in proc.stdout
