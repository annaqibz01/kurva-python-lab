"""Dual-resolution sparse tiling with coarse global pass and Hann-blended fine tiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kurva_core.fields.schema import CHANNEL_NAMES
from kurva_core.inference.onnx_provider import OnnxHybridProvider, normalize_input_batch

if TYPE_CHECKING:
    from kurva_core.inference.budget_governor import AnytimeBudgetGovernor

_IDX_PROB_C0 = CHANNEL_NAMES.index("prob_c0")
_IDX_PROB_JUNC = CHANNEL_NAMES.index("prob_junc_deg3")
_IDX_ALPHA_EDGE = CHANNEL_NAMES.index("alpha_edge")


@dataclass(frozen=True)
class TileBox:
    """Spatial bounds and saliency score for a single fine tile."""

    index: int
    y0: int
    y1: int
    x0: int
    x1: int
    saliency: float


@dataclass
class SparseTilingResult:
    """Output of DualResolutionSparseTiler."""

    field: np.ndarray
    coarse_field: np.ndarray
    total_tiles: int
    active_tiles: int
    skipped_tiles: int
    tile_saliencies: list[float]
    active_tile_indices: list[int]


def _resize_bilinear_chw(tensor: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinearly resize a (C, H, W) float32 tensor to (C, out_h, out_w)."""
    _, in_h, in_w = tensor.shape
    if in_h == out_h and in_w == out_w:
        return tensor.astype(np.float32, copy=False)

    ys = np.linspace(0.0, max(0, in_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, in_w - 1), out_w, dtype=np.float32)

    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (ys - y0)[None, :, None]
    wx = (xs - x0)[None, None, :]

    top = (
        tensor[:, y0[:, None], x0[None, :]] * (1.0 - wx)
        + tensor[:, y0[:, None], x1[None, :]] * wx
    )
    bot = (
        tensor[:, y1[:, None], x0[None, :]] * (1.0 - wx)
        + tensor[:, y1[:, None], x1[None, :]] * wx
    )
    return np.asarray(top * (1.0 - wy) + bot * wy, dtype=np.float32)


def _hann_1d(length: int, overlap: int) -> np.ndarray:
    """Create a 1D raised-cosine taper weight of given length and overlap halo."""
    w = np.ones(length, dtype=np.float32)
    if overlap <= 0 or length <= 2:
        return w
    ramp = min(overlap, length // 2)
    if ramp > 0:
        t = (np.arange(ramp, dtype=np.float32) + 0.5) / float(ramp)
        taper = 0.5 * (1.0 - np.cos(np.pi * t))
        w[:ramp] = taper
        w[-ramp:] = taper[::-1]
    return np.maximum(w, np.float32(1e-4))


def hann_window_2d(height: int, width: int, overlap: int) -> np.ndarray:
    """Separable 2D raised-cosine / Hann blending window."""
    wy = _hann_1d(height, overlap)
    wx = _hann_1d(width, overlap)
    return np.outer(wy, wx).astype(np.float32)


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    """Compute tile start coordinates covering [0, length) with overlap."""
    if length <= tile_size:
        return [0]
    step = max(1, tile_size - overlap)
    starts = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _compute_coarse_saliency(coarse_chw: np.ndarray, coarse_field: np.ndarray) -> np.ndarray:
    """Combine image gradient energy and predicted boundary/ridge channel magnitude."""
    luma = coarse_chw.mean(axis=0)
    gy = np.zeros_like(luma)
    gx = np.zeros_like(luma)
    if luma.shape[0] > 1:
        gy[1:, :] = np.abs(luma[1:, :] - luma[:-1, :])
    if luma.shape[1] > 1:
        gx[:, 1:] = np.abs(luma[:, 1:] - luma[:, :-1])
    grad_energy = np.hypot(gx, gy)

    ridge_mag = (
        np.abs(coarse_field[_IDX_PROB_C0])
        + np.abs(coarse_field[_IDX_PROB_JUNC])
        + np.abs(coarse_field[_IDX_ALPHA_EDGE])
    ) / np.float32(3.0)
    return np.asarray(0.5 * grad_energy + 0.5 * ridge_mag, dtype=np.float32)


class DualResolutionSparseTiler:
    """Coarse-to-fine sparse tiler with separable 2D Hann overlap blending."""

    def __init__(
        self,
        provider: OnnxHybridProvider,
        *,
        tile_size: int = 256,
        overlap: int = 32,
        coarse_scale: float = 0.25,
        saliency_threshold: float = 0.05,
        batch_size: int = 8,
    ) -> None:
        if tile_size <= 0:
            raise ValueError("tile_size must be positive.")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size.")
        if not (0.0 < coarse_scale <= 1.0):
            raise ValueError("coarse_scale must be in (0.0, 1.0].")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.provider = provider
        self.tile_size = tile_size
        self.overlap = overlap
        self.coarse_scale = coarse_scale
        self.saliency_threshold = saliency_threshold
        self.batch_size = batch_size

    def run(
        self,
        image: np.ndarray,
        *,
        budget_governor: AnytimeBudgetGovernor | None = None,
    ) -> SparseTilingResult:
        """Execute coarse global pass and sparse Hann-blended fine inference."""
        nchw = normalize_input_batch(image)
        if nchw.shape[0] != 1:
            raise ValueError(f"Expected single canvas image, got batch size {nchw.shape[0]}.")

        canvas_chw = nchw[0]
        _, height, width = canvas_chw.shape

        coarse_h = max(16, min(height, int(round(height * self.coarse_scale))))
        coarse_w = max(16, min(width, int(round(width * self.coarse_scale))))
        coarse_chw = _resize_bilinear_chw(canvas_chw, coarse_h, coarse_w)
        coarse_field = self.provider.predict_batch(coarse_chw[None, ...])[0]
        saliency_map = _compute_coarse_saliency(coarse_chw, coarse_field)

        y_starts = _compute_tile_starts(height, self.tile_size, self.overlap)
        x_starts = _compute_tile_starts(width, self.tile_size, self.overlap)

        tiles: list[TileBox] = []
        idx = 0
        for y0 in y_starts:
            y1 = min(height, y0 + self.tile_size)
            cy0 = min(coarse_h - 1, int(y0 * coarse_h / height))
            cy1 = max(cy0 + 1, min(coarse_h, int(np.ceil(y1 * coarse_h / height))))
            for x0 in x_starts:
                x1 = min(width, x0 + self.tile_size)
                cx0 = min(coarse_w - 1, int(x0 * coarse_w / width))
                cx1 = max(cx0 + 1, min(coarse_w, int(np.ceil(x1 * coarse_w / width))))
                patch_sal = saliency_map[cy0:cy1, cx0:cx1]
                score = float(0.3 * np.mean(patch_sal) + 0.7 * np.max(patch_sal))
                tiles.append(TileBox(index=idx, y0=y0, y1=y1, x0=x0, x1=x1, saliency=score))
                idx += 1

        active_tiles = [t for t in tiles if t.saliency >= self.saliency_threshold]
        active_tiles.sort(key=lambda t: t.saliency, reverse=True)

        upsampled_coarse = _resize_bilinear_chw(coarse_field, height, width)
        acc = np.zeros_like(upsampled_coarse, dtype=np.float32)
        weight_acc = np.zeros((height, width), dtype=np.float32)
        processed_indices: list[int] = []

        def _process_batch(batch_tiles: list[TileBox]) -> None:
            if not batch_tiles:
                return
            th = batch_tiles[0].y1 - batch_tiles[0].y0
            tw = batch_tiles[0].x1 - batch_tiles[0].x0
            batch_arr = np.stack(
                [canvas_chw[:, t.y0 : t.y1, t.x0 : t.x1] for t in batch_tiles],
                axis=0,
            )
            preds = self.provider.predict_batch(batch_arr)
            win = hann_window_2d(th, tw, self.overlap)
            for t, pred in zip(batch_tiles, preds, strict=True):
                acc[:, t.y0 : t.y1, t.x0 : t.x1] += pred * win[None, :, :]
                weight_acc[t.y0 : t.y1, t.x0 : t.x1] += win
                processed_indices.append(t.index)

        if budget_governor is not None:
            budget_governor.execute_prioritized(
                items=active_tiles,
                priority_fn=lambda t: t.saliency,
                batch_size=self.batch_size,
                process_batch_fn=_process_batch,
            )
        else:
            for start in range(0, len(active_tiles), self.batch_size):
                _process_batch(active_tiles[start : start + self.batch_size])

        mask = weight_acc > 0.0
        blended = upsampled_coarse.copy()
        blended[:, mask] = acc[:, mask] / weight_acc[None, mask]

        return SparseTilingResult(
            field=blended,
            coarse_field=coarse_field,
            total_tiles=len(tiles),
            active_tiles=len(processed_indices),
            skipped_tiles=len(tiles) - len(processed_indices),
            tile_saliencies=[t.saliency for t in tiles],
            active_tile_indices=processed_indices,
        )
