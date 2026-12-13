"""Stage 0 signal extraction: 5x5 Gaussian blur, EdgeImage, SignalImage, and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]

_GAUSSIAN_DENOM = 1.125  # 2 * sigma^2 with sigma = 0.75
_EDGE_NORM_CONST = 3.4641016151377544  # sqrt(12) for 4-neighbor RGBA unit cube


@dataclass(frozen=True)
class EdgeImage:
    """4-neighbor gradient magnitude and edge weights."""

    edge_map_f: FloatArray
    edge_map_u8: UInt8Array
    edge_weights: FloatArray
    edge_weight_scale: float = 42.0
    edge_weight_floor: float = 0.0032


@dataclass(frozen=True)
class SignalImage:
    """Dual spatial-frequency maps for Stage 1 profile classification."""

    map1: FloatArray
    map2: FloatArray


def _gaussian_kernel_5x5() -> FloatArray:
    coords = np.arange(-2, 3, dtype=np.float64)
    dx, dy = np.meshgrid(coords, coords, indexing="ij")
    k = np.exp(-(dx * dx + dy * dy) / _GAUSSIAN_DENOM)
    return k / np.sum(k)


def gaussian_blur_5x5(image_f: FloatArray) -> FloatArray:
    """Apply exact 5x5 Gaussian blur (sigma = 0.75) with reflected boundaries."""
    arr = np.asarray(image_f, dtype=np.float64)
    kernel = _gaussian_kernel_5x5()
    padded = np.pad(arr, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    h, w, c = arr.shape
    out = np.zeros((h, w, c), dtype=np.float64)
    for dy in range(5):
        for dx in range(5):
            out += kernel[dy, dx] * padded[dy : dy + h, dx : dx + w]
    return out


def _four_neighbor_sq_diff_sum(arr: FloatArray) -> FloatArray:
    padded = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    h, w = arr.shape[:2]
    center = padded[1 : 1 + h, 1 : 1 + w]
    up = padded[0:h, 1 : 1 + w] - center
    down = padded[2 : 2 + h, 1 : 1 + w] - center
    left = padded[1 : 1 + h, 0:w] - center
    right = padded[1 : 1 + h, 2 : 2 + w] - center
    return (
        np.sum(up * up, axis=-1)
        + np.sum(down * down, axis=-1)
        + np.sum(left * left, axis=-1)
        + np.sum(right * right, axis=-1)
    )


def compute_edge_image(
    image_f: FloatArray,
    edge_weight_scale: float = 42.0,
    edge_weight_floor: float = 0.0032,
) -> EdgeImage:
    """Compute 4-neighbor EdgeImage and edge weights."""
    sq_sum = _four_neighbor_sq_diff_sum(np.asarray(image_f, dtype=np.float64))
    u8 = np.clip(np.sqrt(sq_sum) * 255.0 / _EDGE_NORM_CONST, 0.0, 255.0).astype(np.uint8)
    weights = np.maximum(edge_weight_floor, np.exp(-edge_weight_scale * sq_sum))
    return EdgeImage(
        edge_map_f=sq_sum,
        edge_map_u8=u8,
        edge_weights=weights,
        edge_weight_scale=edge_weight_scale,
        edge_weight_floor=edge_weight_floor,
    )


def compute_signal_image(image_f: FloatArray, blurred_f: FloatArray | None = None) -> SignalImage:
    """Compute SignalImage map1 (unblurred 4-diff) and map2 (blurred Laplacian diff)."""
    arr = np.asarray(image_f, dtype=np.float64)
    blur = gaussian_blur_5x5(arr) if blurred_f is None else np.asarray(blurred_f, dtype=np.float64)
    map1 = _four_neighbor_sq_diff_sum(arr)

    padded = np.pad(blur, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    h, w = blur.shape[:2]
    nb_mean = 0.25 * (
        padded[0:h, 1 : 1 + w]
        + padded[2 : 2 + h, 1 : 1 + w]
        + padded[1 : 1 + h, 0:w]
        + padded[1 : 1 + h, 2 : 2 + w]
    )
    diff = blur - nb_mean
    map2 = np.sum(diff * diff, axis=-1)
    return SignalImage(map1=map1, map2=map2)


def estimate_noise_sigma(image: FloatArray) -> float:
    """Estimate high-frequency noise sigma via median absolute Laplacian."""
    arr = np.asarray(image, dtype=np.float64)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2] if arr.ndim == 3 else arr
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    lap = (
        luma[0:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, 0:-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    )
    mad = float(np.median(np.abs(lap)))
    return mad / (0.6745 * np.sqrt(20.0))


def estimate_edge_blur(image: FloatArray) -> float:
    """Estimate normalized edge blur width in [0, 1]."""
    arr = np.asarray(image, dtype=np.float64)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2] if arr.ndim == 3 else arr
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.hypot(gx, gy)
    strong = grad > float(np.percentile(grad, 90))
    if not np.any(strong):
        return 0.0
    ratio = float(np.mean(grad)) / max(float(np.mean(grad[strong])), 1e-6)
    return float(np.clip(ratio * 2.0, 0.0, 1.0))


def estimate_blend_gamma(image: FloatArray) -> float:
    """Estimate effective gamma of anti-aliased edge blending."""
    blur = estimate_edge_blur(image)
    return 1.0 + 1.2 * blur


def compute_active_tile_mask(image: FloatArray, tile_size: int = 16, threshold: float = 1e-3) -> BoolArray:
    """Compute boolean mask of active tiles with color variance above threshold."""
    arr = np.asarray(image, dtype=np.float64)
    h, w = arr.shape[:2]
    th = max(1, (h + tile_size - 1) // tile_size)
    tw = max(1, (w + tile_size - 1) // tile_size)
    mask = np.zeros((th, tw), dtype=bool)
    for ty in range(th):
        y0, y1 = ty * tile_size, min(h, (ty + 1) * tile_size)
        for tx in range(tw):
            x0, x1 = tx * tile_size, min(w, (tx + 1) * tile_size)
            patch = arr[y0:y1, x0:x1]
            mask[ty, tx] = float(np.var(patch)) > threshold
    return mask


def recover_subpixel_stroke(image: FloatArray, threshold: float = 0.15) -> FloatArray:
    """Recover thin sub-pixel stroke response via local directional contrast."""
    arr = np.asarray(image, dtype=np.float64)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2] if arr.ndim == 3 else arr
    padded = np.pad(luma, 1, mode="reflect")
    h, w = luma.shape
    c = padded[1 : 1 + h, 1 : 1 + w]
    h_resp = np.abs(c - 0.5 * (padded[1 : 1 + h, 0:w] + padded[1 : 1 + h, 2 : 2 + w]))
    v_resp = np.abs(c - 0.5 * (padded[0:h, 1 : 1 + w] + padded[2 : 2 + h, 1 : 1 + w]))
    resp = np.maximum(h_resp, v_resp)
    return np.where(resp >= threshold, resp, 0.0)
