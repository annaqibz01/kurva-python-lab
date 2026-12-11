"""Oklab color-space conversions, edge-preserving smoothing, and speckle absorption."""

from __future__ import annotations

from collections import deque

import numpy as np


def to_srgb_float(image_srgb: np.ndarray) -> np.ndarray:
    """Normalize sRGB uint8 or float array to float32 in [0, 1]."""
    arr = np.asarray(image_srgb)
    if arr.dtype == np.uint8:
        return arr[..., :3].astype(np.float32) / 255.0
    f = arr[..., :3].astype(np.float32)
    return np.clip(f / 255.0 if float(f.max()) > 1.0 else f, 0.0, 1.0)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB [0, 1] image to Oklab."""
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m_ = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s_ = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def oklab_to_srgb_uint8(oklab: np.ndarray) -> np.ndarray:
    """Convert Oklab colors to uint8 sRGB."""
    L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l3, m3, s3 = l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_
    r = np.clip(+4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3, 0.0, 1.0)
    g = np.clip(-1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3, 0.0, 1.0)
    bl = np.clip(-0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3, 0.0, 1.0)
    lin = np.stack([r, g, bl], axis=-1)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def compute_gradient_mag(oklab: np.ndarray) -> np.ndarray:
    """Compute finite-difference Oklab gradient magnitude."""
    gx = np.diff(oklab, axis=1, prepend=oklab[:, :1, :])
    gy = np.diff(oklab, axis=0, prepend=oklab[:1, :, :])
    return np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))


def guided_smooth_oklab(oklab: np.ndarray) -> np.ndarray:
    """Fast 3x3 edge-preserving bilateral smooth in Oklab space."""
    pad = np.pad(oklab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w, _ = oklab.shape
    acc = np.zeros_like(oklab, dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nbr = pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            d2 = np.sum((nbr - oklab) ** 2, axis=-1, keepdims=True)
            wt = np.exp(-d2 / (2.0 * 0.045 * 0.045))
            acc += wt * nbr
            wsum += wt
    return acc / np.maximum(wsum, 1e-6)


def absorb_speckles(
    label_map: np.ndarray,
    centers: np.ndarray,
    min_area_px: int,
    contrast_guard: float = 0.0,
    protect_elongated: bool = False,
) -> np.ndarray:
    """Absorb small regions while protecting high-contrast micro-features and strokes."""
    if min_area_px <= 1:
        return label_map
    h, w = label_map.shape
    out = label_map.copy()
    visited = np.zeros((h, w), dtype=bool)
    absorb_thresh = min(0.06, contrast_guard) if contrast_guard > 0.0 else float("inf")
    for sy in range(h):
        for sx in range(w):
            if visited[sy, sx]:
                continue
            lbl = int(out[sy, sx])
            q: deque[tuple[int, int]] = deque([(sy, sx)])
            visited[sy, sx] = True
            comp: list[tuple[int, int]] = []
            nbr_counts: dict[int, int] = {}
            min_y, max_y, min_x, max_x = sy, sy, sx, sx
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                min_y, max_y = min(min_y, cy), max(max_y, cy)
                min_x, max_x = min(min_x, cx), max(max_x, cx)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        nl = int(out[ny, nx])
                        if nl == lbl and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                        elif nl != lbl:
                            nbr_counts[nl] = nbr_counts.get(nl, 0) + 1
            if len(comp) < min_area_px and nbr_counts:
                if protect_elongated:
                    bh, bw = max_y - min_y + 1, max_x - min_x + 1
                    if max(bh, bw) >= 5 and max(bh, bw) / max(1, min(bh, bw)) >= 3.0:
                        continue
                best_nbr = max(nbr_counts.items(), key=lambda kv: kv[1])[0]
                if contrast_guard > 0.0:
                    de = float(np.linalg.norm(centers[lbl] - centers[best_nbr]))
                    if de >= absorb_thresh:
                        continue
                for cy, cx in comp:
                    out[cy, cx] = best_nbr
    return out
