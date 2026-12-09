"""Perceptual Oklab residual refinement loop for high-error priority tiles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kurva_core.color.spaces import linear_rgb_to_oklab, oklab_delta_e, srgb_to_linear
from kurva_core.inference.onnx_provider import OnnxHybridProvider, normalize_input_batch
from kurva_core.inference.sparse_tiling import _compute_tile_starts, hann_window_2d

if TYPE_CHECKING:
    from kurva_core.inference.budget_governor import AnytimeBudgetGovernor


@dataclass(frozen=True)
class ResidualTile:
    """Tile coordinates and Oklab perceptual error priority."""

    index: int
    y0: int
    y1: int
    x0: int
    x1: int
    delta_e_score: float


@dataclass
class RefinementResult:
    """Structured output of OklabResidualRefiner."""

    field: np.ndarray
    reconstruction_srgb: np.ndarray
    delta_e_map: np.ndarray
    mean_delta_e_history: list[float]
    p95_delta_e_history: list[float]
    iterations_run: int
    converged: bool
    refined_tile_count: int


def _to_srgb_float_hwc(image: np.ndarray) -> np.ndarray:
    """Normalize (H, W, 3) sRGB image to float32 in [0, 1]."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected (H, W, 3+) sRGB image, got shape {arr.shape}.")
    rgb = arr[..., :3]
    if np.issubdtype(rgb.dtype, np.integer):
        out = rgb.astype(np.float32) / np.float32(255.0)
    else:
        out = rgb.astype(np.float32, copy=False)
    return np.clip(out, 0.0, 1.0)


def compute_oklab_delta_e_map(
    target_srgb: np.ndarray,
    reconstruction_srgb: np.ndarray,
) -> np.ndarray:
    """Compute per-pixel perceptual Oklab error sqrt(dL^2 + da^2 + db^2)."""
    target_f = _to_srgb_float_hwc(target_srgb)
    recon_f = _to_srgb_float_hwc(reconstruction_srgb)
    if target_f.shape != recon_f.shape:
        raise ValueError(
            f"Target shape {target_f.shape} does not match reconstruction shape {recon_f.shape}."
        )
    target_lab = linear_rgb_to_oklab(srgb_to_linear(target_f))
    recon_lab = linear_rgb_to_oklab(srgb_to_linear(recon_f))
    return np.asarray(oklab_delta_e(target_lab, recon_lab), dtype=np.float32)


class OklabResidualRefiner:
    """Iterative Oklab residual refiner targeting localized high-error tiles."""

    def __init__(
        self,
        provider: OnnxHybridProvider,
        *,
        tile_size: int = 256,
        overlap: int = 32,
        delta_e_threshold: float = 0.03,
        convergence_tol: float = 0.015,
        max_refinement_iters: int = 3,
        batch_size: int = 8,
    ) -> None:
        if tile_size <= 0:
            raise ValueError("tile_size must be positive.")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size.")
        if max_refinement_iters <= 0:
            raise ValueError("max_refinement_iters must be positive.")

        self.provider = provider
        self.tile_size = tile_size
        self.overlap = overlap
        self.delta_e_threshold = delta_e_threshold
        self.convergence_tol = convergence_tol
        self.max_refinement_iters = max_refinement_iters
        self.batch_size = batch_size

    def refine(
        self,
        target_srgb: np.ndarray,
        initial_field: np.ndarray,
        initial_reconstruction_srgb: np.ndarray,
        reconstruct_fn: Callable[[np.ndarray], np.ndarray],
        *,
        budget_governor: AnytimeBudgetGovernor | None = None,
    ) -> RefinementResult:
        """Iteratively refine high-error Oklab residual tiles up to convergence."""
        target_hwc = _to_srgb_float_hwc(target_srgb)
        target_chw = normalize_input_batch(target_hwc)[0]
        height, width, _ = target_hwc.shape

        current_field = np.asarray(initial_field, dtype=np.float32).copy()
        current_recon = _to_srgb_float_hwc(initial_reconstruction_srgb)

        mean_history: list[float] = []
        p95_history: list[float] = []
        refined_tile_count = 0
        iterations_run = 0
        converged = False

        y_starts = _compute_tile_starts(height, self.tile_size, self.overlap)
        x_starts = _compute_tile_starts(width, self.tile_size, self.overlap)

        for _ in range(self.max_refinement_iters):
            delta_e_map = compute_oklab_delta_e_map(target_hwc, current_recon)
            mean_de = float(np.mean(delta_e_map))
            p95_de = float(np.percentile(delta_e_map, 95))
            mean_history.append(mean_de)
            p95_history.append(p95_de)

            if mean_de <= self.convergence_tol and p95_de <= self.delta_e_threshold:
                converged = True
                break

            priority_tiles: list[ResidualTile] = []
            idx = 0
            for y0 in y_starts:
                y1 = min(height, y0 + self.tile_size)
                for x0 in x_starts:
                    x1 = min(width, x0 + self.tile_size)
                    tile_de = delta_e_map[y0:y1, x0:x1]
                    score = float(np.percentile(tile_de, 95))
                    if score > self.delta_e_threshold:
                        priority_tiles.append(
                            ResidualTile(
                                index=idx,
                                y0=y0,
                                y1=y1,
                                x0=x0,
                                x1=x1,
                                delta_e_score=score,
                            )
                        )
                    idx += 1

            if not priority_tiles:
                converged = True
                break

            priority_tiles.sort(key=lambda t: t.delta_e_score, reverse=True)
            iterations_run += 1

            acc = np.zeros_like(current_field, dtype=np.float32)
            weight_acc = np.zeros((height, width), dtype=np.float32)

            def _refine_batch(batch_tiles: list[ResidualTile]) -> None:
                nonlocal refined_tile_count
                if not batch_tiles:
                    return
                th = batch_tiles[0].y1 - batch_tiles[0].y0
                tw = batch_tiles[0].x1 - batch_tiles[0].x0
                batch_arr = np.stack(
                    [target_chw[:, t.y0 : t.y1, t.x0 : t.x1] for t in batch_tiles],
                    axis=0,
                )
                preds = self.provider.predict_batch(batch_arr)
                win = hann_window_2d(th, tw, self.overlap)
                for t, pred in zip(batch_tiles, preds, strict=True):
                    acc[:, t.y0 : t.y1, t.x0 : t.x1] += pred * win[None, :, :]
                    weight_acc[t.y0 : t.y1, t.x0 : t.x1] += win
                    refined_tile_count += 1

            if budget_governor is not None:
                report = budget_governor.execute_prioritized(
                    items=priority_tiles,
                    priority_fn=lambda t: t.delta_e_score,
                    batch_size=self.batch_size,
                    process_batch_fn=_refine_batch,
                )
                if report.budget_exhausted and report.completed_tiles == 0:
                    break
            else:
                for start in range(0, len(priority_tiles), self.batch_size):
                    _refine_batch(priority_tiles[start : start + self.batch_size])

            mask = weight_acc > 0.0
            if np.any(mask):
                current_field[:, mask] = acc[:, mask] / weight_acc[None, mask]
                current_recon = _to_srgb_float_hwc(reconstruct_fn(current_field))

        final_delta_e = compute_oklab_delta_e_map(target_hwc, current_recon)
        final_mean = float(np.mean(final_delta_e))
        final_p95 = float(np.percentile(final_delta_e, 95))
        if not mean_history or (
            iterations_run > 0 and (final_mean != mean_history[-1] or final_p95 != p95_history[-1])
        ):
            mean_history.append(final_mean)
            p95_history.append(final_p95)
            if final_mean <= self.convergence_tol and final_p95 <= self.delta_e_threshold:
                converged = True

        return RefinementResult(
            field=current_field,
            reconstruction_srgb=current_recon,
            delta_e_map=final_delta_e,
            mean_delta_e_history=mean_history,
            p95_delta_e_history=p95_history,
            iterations_run=iterations_run,
            converged=converged,
            refined_tile_count=refined_tile_count,
        )
