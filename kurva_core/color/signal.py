"""Stage 0 sub-pixel signal, blend-gamma, noise, blur, and active-tile estimators."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, sobel

from kurva_core.color.spaces import _normalize_srgb, srgb_to_linear

_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float64,
)
_GAMMA_CANDIDATES = np.linspace(1.0, 2.2, 25, dtype=np.float64)


def _to_luma(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 luminance from a 2D grayscale or (H, W, 3) array."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _collinearity_residual(
    samples: np.ndarray, fg: np.ndarray, bg: np.ndarray, gamma: float
) -> float:
    """Measure mean distance of transition pixels to the segment [fg^g, bg^g]."""
    fg_g = np.power(np.clip(fg, 1e-6, 1.0), gamma)
    bg_g = np.power(np.clip(bg, 1e-6, 1.0), gamma)
    pts_g = np.power(np.clip(samples, 1e-6, 1.0), gamma)
    delta = fg_g - bg_g
    denom = float(np.dot(delta, delta))
    if denom < 1e-8:
        return 0.0
    rel = pts_g - bg_g
    t = np.clip((rel @ delta) / denom, 0.0, 1.0)
    proj = bg_g + t[:, None] * delta[None, :]
    return float(np.mean(np.sum((pts_g - proj) ** 2, axis=1)))


def estimate_blend_gamma(image_srgb: np.ndarray) -> float:
    """Estimate effective compositing gamma in [1.0, 2.2] from step-edge profiles."""
    srgb = _normalize_srgb(image_srgb)
    if srgb.ndim == 2:
        srgb = np.repeat(srgb[..., None], 3, axis=-1)
    linear = srgb_to_linear(srgb, dtype=np.float64)
    luma = _to_luma(linear)
    gx = np.abs(sobel(luma, axis=1))
    gy = np.abs(sobel(luma, axis=0))
    grad = np.hypot(gx, gy)
    h, w = luma.shape
    if h < 7 or w < 7 or float(np.max(grad)) < 1e-3:
        return 2.2

    thresh = 0.35 * float(np.max(grad))
    ys, xs = np.where((grad[3:-3, 3:-3] >= thresh))
    if ys.size == 0:
        return 2.2

    scores = np.zeros_like(_GAMMA_CANDIDATES)
    used = 0
    for y_off, x_off in zip(ys[:256], xs[:256]):
        y, x = int(y_off) + 3, int(x_off) + 3
        horizontal = gx[y, x] >= gy[y, x]
        line = srgb[y, x - 2 : x + 3] if horizontal else srgb[y - 2 : y + 3, x]
        fg, bg, mid = line[0], line[-1], line[1:-1]
        if np.linalg.norm(fg - bg) < 0.15:
            continue
        for idx, g in enumerate(_GAMMA_CANDIDATES):
            scores[idx] += _collinearity_residual(mid, fg, bg, float(g))
        used += 1

    if used == 0:
        return 2.2
    best_idx = int(np.argmin(scores))
    return float(_GAMMA_CANDIDATES[best_idx])


def recover_subpixel_stroke(profile_linear: np.ndarray) -> tuple[float, float]:
    """Recover sub-pixel stroke width and centroid over normal window k in {-1, 0, +1}."""
    alpha = np.asarray(profile_linear, dtype=np.float64).ravel()
    if alpha.size != 3:
        raise ValueError(f"Expected 3-sample normal window (-1, 0, +1), got {alpha.size}")
    alpha = np.clip(alpha, 0.0, 1.0)
    w_est = float(np.sum(alpha))
    if w_est <= 1e-8:
        return 0.0, 0.0
    k = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    x0_est = float(np.sum(k * alpha) / w_est)
    return w_est, x0_est


def estimate_noise_sigma(gray_linear: np.ndarray) -> float:
    """Estimate additive Gaussian noise std using Immerkaer (1996) Laplacian operator."""
    img = _to_luma(gray_linear)
    h, w = img.shape
    if h < 3 or w < 3:
        return 0.0
    resp = convolve(img, _IMMERKAER_KERNEL, mode="reflect")
    interior = resp[1:-1, 1:-1]
    n = float(interior.size)
    return float(np.sqrt(np.pi / 2.0) * (1.0 / (6.0 * n)) * np.sum(np.abs(interior)))


def estimate_edge_blur(gray_linear: np.ndarray) -> float:
    """Estimate mean edge spread width in pixels (Marziliano et al., 2002)."""
    img = _to_luma(gray_linear)
    gx = sobel(img, axis=1)
    abs_gx = np.abs(gx)
    max_g = float(np.max(abs_gx))
    if max_g < 1e-5:
        return 0.0

    thresh = 0.25 * max_g
    h, w = img.shape
    widths: list[int] = []
    ys, xs = np.where(abs_gx[:, 1:-1] >= thresh)
    for y, x_off in zip(ys[:512], xs[:512]):
        x = int(x_off) + 1
        sign = 1.0 if gx[y, x] > 0 else -1.0
        left = x
        while left > 0 and sign * (img[y, left] - img[y, left - 1]) > 1e-4:
            left -= 1
        right = x
        while right < w - 1 and sign * (img[y, right + 1] - img[y, right]) > 1e-4:
            right += 1
        if right > left:
            widths.append(right - left)
    return float(np.mean(widths)) if widths else 0.0


def compute_active_tile_mask(
    linear_rgb: np.ndarray,
    tile_size: int = 256,
    stride: int = 224,
    energy_threshold: float = 1e-4,
) -> np.ndarray:
    """Compute boolean active-tile mask from local gradient energy for sparse tiling."""
    luma = _to_luma(linear_rgb)
    h, w = luma.shape
    gx = sobel(luma, axis=1)
    gy = sobel(luma, axis=0)
    energy = gx * gx + gy * gy

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    for r, y0 in enumerate(ys):
        y1 = min(h, y0 + tile_size)
        for c, x0 in enumerate(xs):
            x1 = min(w, x0 + tile_size)
            tile_energy = float(np.mean(energy[y0:y1, x0:x1]))
            mask[r, c] = tile_energy >= energy_threshold
    return mask
