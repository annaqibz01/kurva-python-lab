"""Unit and integration tests for Phase 4 ONNX hybrid inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kurva_core.fields.schema import CHANNEL_NAMES, FEATURE_SCHEMA_VERSION, FIELD_NUM_CHANNELS
from kurva_core.inference import (
    AnytimeBudgetGovernor,
    DualResolutionSparseTiler,
    OklabResidualRefiner,
    OnnxHybridProvider,
)


def _valid_manifest() -> dict[str, object]:
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "num_channels": FIELD_NUM_CHANNELS,
        "channel_names": list(CHANNEL_NAMES),
        "input_rank": 4,
        "output_rank": 4,
        "input_shape": [None, 3, None, None],
        "output_shape": [None, FIELD_NUM_CHANNELS, None, None],
    }


def _mock_edge_runner(inputs: np.ndarray) -> np.ndarray:
    """Deterministic mock runner: channel 5 (prob_c0) & 9 (alpha_edge) track luma gradients."""
    n, _, h, w = inputs.shape
    out = np.zeros((n, FIELD_NUM_CHANNELS, h, w), dtype=np.float32)
    luma = inputs.mean(axis=1)
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    if w > 1:
        gx[:, :, 1:] = np.abs(luma[:, :, 1:] - luma[:, :, :-1])
    if h > 1:
        gy[:, 1:, :] = np.abs(luma[:, 1:, :] - luma[:, :-1, :])
    edge = np.hypot(gx, gy)
    out[:, 0, :, :] = luma
    out[:, 5, :, :] = edge
    out[:, 9, :, :] = edge
    return out


def test_onnx_provider_rejects_invalid_manifest_and_runs_batched(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    bad_manifest = _valid_manifest()
    bad_manifest["num_channels"] = 9
    manifest_file.write_text(json.dumps(bad_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="FIELD_NUM_CHANNELS=11"):
        OnnxHybridProvider(
            model_path=tmp_path / "backbone_fp32.onnx",
            manifest_path=manifest_file,
            runner=_mock_edge_runner,
        )

    bad_order = _valid_manifest()
    bad_order["channel_names"] = list(reversed(CHANNEL_NAMES))
    manifest_file.write_text(json.dumps(bad_order), encoding="utf-8")
    with pytest.raises(ValueError, match="expected order"):
        OnnxHybridProvider(
            model_path=tmp_path / "backbone_fp32.onnx",
            manifest_path=manifest_file,
            runner=_mock_edge_runner,
        )

    manifest_file.write_text(json.dumps(_valid_manifest()), encoding="utf-8")
    provider = OnnxHybridProvider(
        model_path=tmp_path / "backbone_fp32.onnx",
        manifest_path=manifest_file,
        runner=_mock_edge_runner,
    )

    batch_uint8 = np.full((3, 32, 32, 4), 128, dtype=np.uint8)
    preds = provider.predict_batch(batch_uint8)
    assert preds.shape == (3, FIELD_NUM_CHANNELS, 32, 32)
    assert preds.dtype == np.float32
    assert np.allclose(preds[:, 0], 128.0 / 255.0, atol=1e-5)


def test_sparse_tiler_skips_background_and_blends_seamlessly() -> None:
    provider = OnnxHybridProvider(manifest=_valid_manifest(), runner=_mock_edge_runner)
    tiler = DualResolutionSparseTiler(
        provider,
        tile_size=128,
        overlap=32,
        coarse_scale=0.25,
        saliency_threshold=0.05,
        batch_size=4,
    )

    # 256x256 canvas with a sharp edge only in the top-left quadrant; bottom-right is flat.
    canvas = np.full((256, 256, 3), 0.2, dtype=np.float32)
    canvas[20:100, 20:140, :] = 0.9

    result = tiler.run(canvas)
    assert result.field.shape == (FIELD_NUM_CHANNELS, 256, 256)
    assert result.total_tiles > result.active_tiles
    assert result.skipped_tiles >= 1
    assert result.active_tiles >= 1

    # Check smooth continuity across horizontal overlap seam around x=96..128.
    seam_slice = result.field[0, 10:15, 90:134]
    diffs = np.abs(np.diff(seam_slice, axis=1))
    assert float(np.max(diffs)) < 0.05


def test_oklab_residual_refiner_reduces_error_and_converges_early() -> None:
    provider = OnnxHybridProvider(manifest=_valid_manifest(), runner=_mock_edge_runner)
    refiner = OklabResidualRefiner(
        provider,
        tile_size=64,
        overlap=16,
        delta_e_threshold=0.02,
        convergence_tol=0.01,
        max_refinement_iters=4,
    )

    target = np.full((128, 128, 3), 0.25, dtype=np.float32)
    target[16:48, 16:48, :] = 0.85
    initial_field = np.full((FIELD_NUM_CHANNELS, 128, 128), 0.25, dtype=np.float32)
    initial_recon = np.full((128, 128, 3), 0.25, dtype=np.float32)

    def _reconstruct(field: np.ndarray) -> np.ndarray:
        # Blend reconstruction toward channel 0 prediction to simulate solver update.
        return np.repeat(field[0, :, :, None], 3, axis=2)

    result = refiner.refine(
        target_srgb=target,
        initial_field=initial_field,
        initial_reconstruction_srgb=initial_recon,
        reconstruct_fn=_reconstruct,
    )
    assert result.converged is True
    assert result.iterations_run == 1
    assert result.mean_delta_e_history[-1] < result.mean_delta_e_history[0]
    assert result.refined_tile_count >= 1

    # Early convergence on already-matching reconstruction requires 0 refinement passes.
    early = refiner.refine(
        target_srgb=target,
        initial_field=result.field,
        initial_reconstruction_srgb=target,
        reconstruct_fn=_reconstruct,
    )
    assert early.converged is True
    assert early.iterations_run == 0
    assert early.refined_tile_count == 0


def test_anytime_budget_governor_prioritizes_and_halts_on_budget() -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    governor = AnytimeBudgetGovernor(budget_ms=10.0, clock=fake_clock)
    items = [(0, 0.1), (1, 0.9), (2, 0.5), (3, 0.8)]
    processed: list[int] = []

    def process_batch(batch: list[tuple[int, float]]) -> None:
        for item_id, _ in batch:
            processed.append(item_id)
        now[0] += 0.006  # 6 ms per batch -> second batch exceeds 10 ms budget.

    report = governor.execute_prioritized(
        items=items,
        priority_fn=lambda x: x[1],
        batch_size=1,
        process_batch_fn=process_batch,
    )

    assert processed == [1, 3]
    assert report.completed_tiles == 2
    assert report.skipped_tiles == 2
    assert report.budget_exhausted is True
    assert report.elapsed_ms >= 10.0

    # Integration with DualResolutionSparseTiler under tight max_tiles cap.
    provider = OnnxHybridProvider(manifest=_valid_manifest(), runner=_mock_edge_runner)
    tiler = DualResolutionSparseTiler(
        provider,
        tile_size=64,
        overlap=16,
        coarse_scale=0.5,
        saliency_threshold=0.01,
        batch_size=1,
    )
    canvas = np.zeros((128, 128, 3), dtype=np.float32)
    canvas[:, 64:, :] = 1.0
    canvas[64:, :, :] = 0.5
    capped_gov = AnytimeBudgetGovernor(budget_ms=1000.0, max_tiles=2)
    res = tiler.run(canvas, budget_governor=capped_gov)
    assert res.active_tiles == 2
    assert capped_gov.last_report is not None
    assert capped_gov.last_report.budget_exhausted is True
