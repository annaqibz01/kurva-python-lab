"""Stage 1 PaletteFinder: 16-bin 26-connected peak detection, K-Means, and 62-feature K selector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kurva_core.color.signal import compute_edge_image
from kurva_core.color.spaces import linear_rgb_to_oklab, oklab_to_linear_rgb, srgb_to_linear

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


@dataclass(frozen=True)
class PaletteResult:
    """Quantized palette in Oklab and sRGB, plus pixel label assignments."""

    k: int
    centroids_oklab: FloatArray
    centroids_rgba: FloatArray
    labels: IntArray
    err_term: float
    total_cost: float
    features_62: tuple[float, ...]


def detect_histogram_peaks(
    oklab_pixels: FloatArray,
    srgb_pixels: FloatArray,
    weights: FloatArray,
    bins_per_ch: int = 16,
    peak_thresh: float = 2.0,
) -> tuple[FloatArray, NDArray[np.float64]]:
    """Build weighted 16x16x16 3D histogram and extract 26-connected local maxima >= peak_thresh."""
    rgb = np.clip(srgb_pixels[..., :3], 0.0, 1.0).reshape(-1, 3)
    lab = oklab_pixels.reshape(-1, 3)
    w = weights.reshape(-1)

    idx = np.clip(np.floor(rgb * (bins_per_ch - 1e-6)).astype(np.int32), 0, bins_per_ch - 1)
    flat = idx[:, 0] * (bins_per_ch * bins_per_ch) + idx[:, 1] * bins_per_ch + idx[:, 2]
    n_bins = bins_per_ch ** 3

    hist = np.bincount(flat, weights=w, minlength=n_bins).reshape(bins_per_ch, bins_per_ch, bins_per_ch)
    lab_sum = np.zeros((n_bins, 3), dtype=np.float64)
    for c in range(3):
        lab_sum[:, c] = np.bincount(flat, weights=w * lab[:, c], minlength=n_bins)

    padded = np.pad(hist, 1, mode="constant", constant_values=-1.0)
    is_peak = hist >= peak_thresh
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                nb = padded[1 + dz : 1 + dz + bins_per_ch, 1 + dy : 1 + dy + bins_per_ch, 1 + dx : 1 + dx + bins_per_ch]
                is_peak &= hist >= nb

    pz, py, px = np.where(is_peak)
    if len(pz) == 0:
        top_flat = int(np.argmax(hist))
        mean_lab = lab_sum[top_flat] / max(float(hist.ravel()[top_flat]), 1e-9)
        return mean_lab.reshape(1, 3), np.array([float(hist.ravel()[top_flat])], dtype=np.float64)

    p_flat = pz * (bins_per_ch * bins_per_ch) + py * bins_per_ch + px
    p_wts = hist[pz, py, px]
    order = np.argsort(-p_wts)
    p_flat = p_flat[order]
    p_wts = p_wts[order]
    centroids = lab_sum[p_flat] / np.maximum(p_wts[:, None], 1e-9)
    return centroids, p_wts


def _kmeans_oklab(
    lab_flat: FloatArray,
    w_flat: FloatArray,
    init_centers: FloatArray,
    k: int,
    max_iter: int = 10,
    tol: float = 0.01,
) -> tuple[FloatArray, IntArray, float, float]:
    """Run weighted Oklab K-Means for up to max_iter iterations."""
    n = lab_flat.shape[0]
    if init_centers.shape[0] >= k:
        centers = init_centers[:k].copy()
    else:
        rng = np.random.default_rng(42 + k)
        extra_idx = rng.choice(n, size=k - init_centers.shape[0], replace=True)
        centers = np.vstack([init_centers, lab_flat[extra_idx]])

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        dists = np.sum((lab_flat[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1).astype(np.int32)
        new_centers = centers.copy()
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                cw = w_flat[mask]
                w_sum = float(np.sum(cw))
                if w_sum > 1e-12:
                    new_centers[ci] = np.sum(lab_flat[mask] * cw[:, None], axis=0) / w_sum
        move = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        if move < tol:
            break

    assigned = centers[labels]
    pixel_cost = w_flat * np.sum((lab_flat - assigned) ** 2, axis=1)
    err_term = math.log10(float(np.sum(pixel_cost)) + 1.0)
    cl_weights = np.bincount(labels, weights=w_flat, minlength=k)
    min_cl_wt = float(np.min(cl_weights)) if k > 0 else 0.0
    return centers, labels, err_term, min_cl_wt


def extract_62_palette_features(
    num_unique: int,
    n_pixels: int,
    k_vals: list[int],
    err_terms: list[float],
    total_costs: list[float],
    peak_wts: FloatArray,
    min_cl_wts: list[float],
) -> list[float]:
    """Extract 62-feature candidate palette profile q[0..61]."""
    q = [0.0] * 62
    q[0] = float(num_unique)
    q[1] = float(n_pixels)

    order_tot = np.argsort(total_costs)
    order_err = np.argsort(err_terms)
    for i in range(4):
        q[2 + i] = float(k_vals[int(order_tot[i])])
        q[6 + i] = float(k_vals[int(order_err[i])])
        q[10 + i] = float(err_terms[int(order_err[i])])

    rank_tot = np.argsort(order_tot)
    rank_err = np.argsort(order_err)
    for i in range(11):
        q[14 + i] = float(rank_tot[i])
        q[25 + i] = float(rank_err[i])

    q[36] = float(len(peak_wts))
    q[37] = float(np.min(peak_wts)) if len(peak_wts) > 0 else 0.0

    min_e, max_e = float(min(err_terms)), float(max(err_terms))
    span = max(max_e - min_e, 1e-9)
    for i in range(11):
        q[38 + i] = (err_terms[i] - min_e) / span
    q[49] = min_e
    q[50] = max_e

    for i in range(min(10, len(min_cl_wts))):
        q[51 + i] = float(min_cl_wts[i])
    q[61] = float(min_cl_wts[-1]) if min_cl_wts else 0.0
    return q


def select_optimal_k(q: list[float], total_costs: list[float], k_vals: list[int]) -> int:
    """Clean-room optimal K selector balancing MDL total_cost and histogram peak count."""
    best_idx = int(np.argmin(total_costs))
    best_k = k_vals[best_idx]
    num_unique = q[0]
    num_peaks = int(round(q[36]))
    if num_unique <= 2.0:
        return 2
    if 2 <= num_peaks <= 6 and q[50] < 2.2:
        return min(best_k, num_peaks)
    return best_k


def quantize_image_oklab(
    image_f: FloatArray,
    cost_per_color: float = 0.15,
    k_override: int | None = None,
) -> PaletteResult:
    """Run Stage 1 PaletteFinder using 16-bin 26-peak initialization and Oklab K-Means."""
    arr = np.asarray(image_f, dtype=np.float64)
    h, w = arr.shape[:2]
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    lab = linear_rgb_to_oklab(srgb_to_linear(rgb))
    edge = compute_edge_image(arr)
    weights = edge.edge_weights

    u8_rgb = np.rint(rgb * 255.0).astype(np.uint32)
    packed = (u8_rgb[..., 0] << 16) | (u8_rgb[..., 1] << 8) | u8_rgb[..., 2]
    num_unique = int(len(np.unique(packed)))

    peaks_lab, peak_wts = detect_histogram_peaks(lab, rgb, weights)
    lab_flat = lab.reshape(-1, 3)
    w_flat = weights.reshape(-1)

    k_vals = list(range(2, 13))
    runs: list[tuple[FloatArray, IntArray, float, float, float]] = []
    for k in k_vals:
        centers, labels, err_term, min_wt = _kmeans_oklab(lab_flat, w_flat, peaks_lab, k)
        tot_cost = err_term + (k - 2) * cost_per_color
        runs.append((centers, labels, err_term, tot_cost, min_wt))

    err_terms = [r[2] for r in runs]
    tot_costs = [r[3] for r in runs]
    min_wts = [r[4] for r in runs]
    q62 = extract_62_palette_features(num_unique, h * w, k_vals, err_terms, tot_costs, peak_wts, min_wts)

    opt_k = max(2, min(12, int(k_override))) if k_override is not None else select_optimal_k(q62, tot_costs, k_vals)
    chosen = runs[opt_k - 2]
    lin_rgb = oklab_to_linear_rgb(chosen[0])
    srgb_c = np.where(lin_rgb <= 0.0031308, lin_rgb * 12.92, 1.055 * np.power(lin_rgb, 1.0 / 2.4) - 0.055)
    rgba_c = np.concatenate([np.clip(srgb_c, 0.0, 1.0), np.ones((opt_k, 1), dtype=np.float64)], axis=1)

    return PaletteResult(
        k=opt_k,
        centroids_oklab=chosen[0],
        centroids_rgba=rgba_c,
        labels=chosen[1].reshape(h, w),
        err_term=chosen[2],
        total_cost=chosen[3],
        features_62=tuple(q62),
    )


def quantize_oklab_regions(image_f: FloatArray, max_colors: int = 12) -> tuple[IntArray, FloatArray]:
    """Compatibility helper returning (label_map, centroids_oklab)."""
    res = quantize_image_oklab(image_f, k_override=min(12, max(2, max_colors)))
    return res.labels, res.centroids_oklab
