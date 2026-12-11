"""Adaptive perceptual Oklab quantizer for deterministic planar region formation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.ndimage import uniform_filter

from kurva_core.color.spaces import (
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_rgb,
    srgb_to_linear,
)


@dataclass(frozen=True)
class OklabQuantizationResult:
    """Deterministic perceptual color partition in Oklab space."""

    label_map: np.ndarray
    palette_srgb: np.ndarray
    mode: str
    stats: dict[str, float]


def _to_srgb_float(image_srgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_srgb)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _srgb_to_oklab(srgb_f: np.ndarray) -> np.ndarray:
    return linear_rgb_to_oklab(srgb_to_linear(srgb_f)).astype(np.float32)


def _oklab_to_srgb_uint8(oklab_centers: np.ndarray) -> np.ndarray:
    lin = oklab_to_linear_rgb(oklab_centers.astype(np.float32))
    srgb = np.clip(linear_to_srgb(lin), 0.0, 1.0)
    return np.round(srgb * 255.0).astype(np.uint8)


def classify_content_complexity(oklab: np.ndarray) -> tuple[str, dict[str, float]]:
    """Classify image as 'flat_graphic' or 'photo' from Oklab gradients and bins."""
    dy = np.linalg.norm(oklab[1:, :, :] - oklab[:-1, :, :], axis=-1)
    dx = np.linalg.norm(oklab[:, 1:, :] - oklab[:, :-1, :], axis=-1)
    grad = np.zeros(oklab.shape[:2], dtype=np.float32)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)

    soft_grad_frac = float(np.mean((grad > 0.008) & (grad < 0.09)))
    scaled = np.stack(
        [
            np.clip(np.round(oklab[..., 0] * 24.0), 0, 24),
            np.clip(np.round((oklab[..., 1] + 0.4) * 30.0), 0, 24),
            np.clip(np.round((oklab[..., 2] + 0.4) * 30.0), 0, 24),
        ],
        axis=-1,
    ).astype(np.int32)
    keys = scaled[..., 0] * 625 + scaled[..., 1] * 25 + scaled[..., 2]
    _, counts = np.unique(keys.ravel(), return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    top6_coverage = float(np.sum(counts_sorted[:6]) / max(1, keys.size))
    unique_bins = int(counts.size)

    is_flat = top6_coverage >= 0.82 and soft_grad_frac <= 0.14 and unique_bins <= 96
    mode = "flat_graphic" if is_flat else "photo"
    return mode, {
        "soft_grad_frac": soft_grad_frac,
        "top6_coverage": top6_coverage,
        "unique_bins": float(unique_bins),
    }


def _guided_smooth_oklab(oklab: np.ndarray, radius: int = 2, eps: float = 0.0025) -> np.ndarray:
    """Fast edge-preserving self-guided filter in Oklab space."""
    size = 2 * radius + 1
    out = np.empty_like(oklab)
    for c in range(3):
        p = oklab[..., c]
        mean_p = uniform_filter(p, size=size, mode="nearest")
        mean_pp = uniform_filter(p * p, size=size, mode="nearest")
        var_p = np.maximum(0.0, mean_pp - mean_p * mean_p)
        a = var_p / (var_p + eps)
        b = (1.0 - a) * mean_p
        mean_a = uniform_filter(a, size=size, mode="nearest")
        mean_b = uniform_filter(b, size=size, mode="nearest")
        out[..., c] = mean_a * p + mean_b
    return out


def _kmeans_pp_oklab(
    flat_oklab: np.ndarray,
    k: int,
    max_iters: int = 12,
) -> np.ndarray:
    """Deterministic k-means++ clustering on Oklab pixels."""
    n = flat_oklab.shape[0]
    k = max(1, min(k, n))
    stride = max(1, n // 16384)
    sample = flat_oklab[::stride]
    m = sample.shape[0]

    rng = np.random.default_rng(0)
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = sample[int(np.argmin(np.linalg.norm(sample, axis=1)))]
    min_d2 = np.sum((sample - centers[0]) ** 2, axis=1)

    for idx in range(1, k):
        total = float(np.sum(min_d2))
        if total <= 1e-12:
            centers[idx] = sample[idx % m]
        else:
            probs = min_d2 / total
            choice = int(rng.choice(m, p=probs))
            centers[idx] = sample[choice]
        d2 = np.sum((sample - centers[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    for _ in range(max_iters):
        dists = np.sum((sample[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centers[c] = np.mean(sample[mask], axis=0)
        if np.max(np.linalg.norm(new_centers - centers, axis=1)) < 1e-4:
            centers = new_centers
            break
        centers = new_centers
    return centers


def _assign_nearest(oklab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    h, w, _ = oklab.shape
    flat = oklab.reshape(-1, 3)
    labels = np.empty(flat.shape[0], dtype=np.int32)
    chunk = 65536
    for start in range(0, flat.shape[0], chunk):
        end = min(flat.shape[0], start + chunk)
        d2 = np.sum((flat[start:end, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(d2, axis=1)
    return labels.reshape(h, w)


def _quantize_flat_graphic(oklab: np.ndarray, num_colors: int) -> np.ndarray:
    flat = oklab.reshape(-1, 3)
    scaled = np.round(flat * 32.0).astype(np.int32)
    uniq, inv, counts = np.unique(scaled, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(counts)[::-1]
    min_dist = 0.08 if num_colors <= 0 else 0.04
    max_k = 16 if num_colors <= 0 else num_colors

    centers: list[np.ndarray] = []
    for idx in order:
        if num_colors <= 0 and counts[idx] < 0.003 * flat.shape[0] and len(centers) >= 2:
            break
        cand = np.mean(flat[inv == idx], axis=0)
        if not centers or all(float(np.linalg.norm(cand - c)) >= min_dist for c in centers):
            centers.append(cand)
        if len(centers) >= max_k:
            break

    if not centers:
        centers = [np.mean(flat, axis=0)]
    return _assign_nearest(oklab, np.stack(centers, axis=0).astype(np.float32))


def _absorb_speckles(label_map: np.ndarray, min_area_px: int) -> np.ndarray:
    if min_area_px <= 1:
        return label_map
    out = label_map.copy()
    h, w = out.shape
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    for lbl in np.unique(out):
        mask = out == lbl
        comp_map, n_comp = nd_label(mask, structure=struct4)
        for cid in range(1, n_comp + 1):
            ys, xs = np.where(comp_map == cid)
            if ys.size >= min_area_px:
                continue
            neighbor_counts: dict[int, int] = {}
            for y, x in zip(ys.tolist(), xs.tolist()):
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w:
                        nlbl = int(out[ny, nx])
                        if nlbl != lbl:
                            neighbor_counts[nlbl] = neighbor_counts.get(nlbl, 0) + 1
            if neighbor_counts:
                best_lbl = max(neighbor_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                out[ys, xs] = best_lbl
    return out


def quantize_oklab_regions(
    image_srgb: np.ndarray,
    *,
    num_colors: int = 0,
    min_area_px: int = 6,
) -> OklabQuantizationResult:
    """Partition an sRGB image into deterministic perceptual Oklab regions."""
    srgb_f = _to_srgb_float(image_srgb)
    oklab = _srgb_to_oklab(srgb_f)
    mode, stats = classify_content_complexity(oklab)

    if mode == "flat_graphic":
        label_map = _quantize_flat_graphic(oklab, num_colors)
    else:
        smoothed = _guided_smooth_oklab(oklab)
        auto_k = int(np.clip(16 + int(stats["unique_bins"]) // 60, 16, 24))
        k = num_colors if num_colors > 0 else auto_k
        centers = _kmeans_pp_oklab(smoothed.reshape(-1, 3), k)
        label_map = _assign_nearest(smoothed, centers)

    label_map = _absorb_speckles(label_map, min_area_px)
    uniq_labels, compact = np.unique(label_map, return_inverse=True)
    compact_map = compact.reshape(label_map.shape).astype(np.int32)

    oklab_means = np.zeros((uniq_labels.size, 3), dtype=np.float32)
    for new_id in range(uniq_labels.size):
        oklab_means[new_id] = np.mean(oklab[compact_map == new_id], axis=0)
    palette_srgb = _oklab_to_srgb_uint8(oklab_means)
    stats["num_palette_colors"] = float(uniq_labels.size)
    return OklabQuantizationResult(
        label_map=compact_map,
        palette_srgb=palette_srgb,
        mode=mode,
        stats=stats,
    )
