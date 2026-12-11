"""Adaptive perceptual Oklab quantizer with plateau unmixing and extremum anchoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kurva_core.inference.oklab_colorspace import (
    absorb_speckles,
    compute_gradient_mag,
    guided_smooth_oklab,
    oklab_to_srgb_uint8,
    srgb_to_oklab,
    to_srgb_float,
)

if TYPE_CHECKING:
    from kurva_core.inference.profile_presets import VectorProfileConfig


@dataclass
class OklabQuantizationResult:
    """Deterministic perceptual color partition and sub-pixel unmixing metadata."""

    label_map: np.ndarray
    palette_srgb: np.ndarray
    alpha_field: np.ndarray
    mode: str
    stats: dict[str, float]


def classify_content_complexity(
    oklab: np.ndarray, grad: np.ndarray
) -> tuple[str, dict[str, float]]:
    """Distinguish flat graphics/logos from continuous-tone realistic photos."""
    step = max(1, int(np.sqrt(oklab.shape[0] * oklab.shape[1] / 8192)))
    sub = oklab[::step, ::step].reshape(-1, 3)
    bins = np.round(sub * 16.0).astype(np.int32)
    unique_bins = int(np.unique(bins, axis=0).shape[0])
    low_grad_ratio = float(np.mean(grad < 0.025))
    mid_grad_ratio = float(np.mean((grad >= 0.006) & (grad < 0.045)))
    is_flat = (unique_bins <= 18 and mid_grad_ratio < 0.14) or (
        low_grad_ratio > 0.90 and unique_bins <= 28
    )
    mode = "flat_graphic" if is_flat else "photo"
    return mode, {
        "unique_bins": float(unique_bins),
        "low_grad_ratio": low_grad_ratio,
        "mid_grad_ratio": mid_grad_ratio,
    }


def _kmeans_pp_oklab(
    pts: np.ndarray,
    k: int,
    max_iters: int = 12,
    seed_pts: np.ndarray | None = None,
) -> np.ndarray:
    n = pts.shape[0]
    k = max(1, min(k, n))
    centers = np.zeros((k, 3), dtype=np.float32)
    start_idx = 0
    if seed_pts is not None and seed_pts.shape[0] > 0:
        take = min(k, seed_pts.shape[0])
        centers[:take] = seed_pts[:take]
        start_idx = take
    if start_idx == 0:
        centers[0] = pts[int(np.argmin(np.sum(pts**2, axis=1)))]
        start_idx = 1
    d2 = np.min(np.sum((pts[:, None, :] - centers[None, :start_idx, :]) ** 2, axis=-1), axis=1)
    for i in range(start_idx, k):
        idx = int(np.argmax(d2))
        centers[i] = pts[idx]
        new_d2 = np.sum((pts - centers[i]) ** 2, axis=1)
        d2 = np.minimum(d2, new_d2)
    for _ in range(max_iters):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=1)
        moved = False
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                nc = np.mean(pts[mask], axis=0)
                if np.sum((nc - centers[ci]) ** 2) > 1e-9:
                    moved = True
                centers[ci] = nc
        if not moved:
            break
    return centers


def _merge_close_centers(
    centers: np.ndarray,
    pts: np.ndarray,
    merge_de: float,
    min_keep: int = 2,
) -> np.ndarray:
    if centers.shape[0] <= min_keep or merge_de <= 0.0:
        return centers
    dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
    counts = np.bincount(np.argmin(dists, axis=1), minlength=centers.shape[0]).astype(np.float32)
    order = np.argsort(-counts)
    kept: list[np.ndarray] = []
    kept_w: list[float] = []
    for idx in order:
        c = centers[idx]
        w = max(1.0, float(counts[idx]))
        merged = False
        for ki, kc in enumerate(kept):
            if float(np.linalg.norm(c - kc)) < merge_de:
                tot = kept_w[ki] + w
                kept[ki] = (kept[ki] * kept_w[ki] + c * w) / tot
                kept_w[ki] = tot
                merged = True
                break
        if not merged:
            kept.append(c.copy())
            kept_w.append(w)
    return np.stack(kept, axis=0).astype(np.float32)


def _extract_extremum_seeds(oklab: np.ndarray, grad: np.ndarray) -> np.ndarray:
    flat = oklab.reshape(-1, 3)
    g_flat = grad.reshape(-1)
    seeds: list[np.ndarray] = []
    l_vals = flat[:, 0]
    dark_mask = l_vals <= np.percentile(l_vals, 1.5)
    bright_mask = l_vals >= np.percentile(l_vals, 98.5)
    if np.any(dark_mask):
        seeds.append(np.median(flat[dark_mask], axis=0))
    if np.any(bright_mask):
        seeds.append(np.median(flat[bright_mask], axis=0))
    hi_grad = g_flat >= np.percentile(g_flat, 92.0)
    if np.any(hi_grad):
        hi_pts = flat[hi_grad]
        seeds.append(hi_pts[int(np.argmin(hi_pts[:, 0]))])
        seeds.append(hi_pts[int(np.argmax(hi_pts[:, 0]))])
    dedup: list[np.ndarray] = []
    for s in seeds:
        if all(float(np.linalg.norm(s - d)) > 0.035 for d in dedup):
            dedup.append(s.astype(np.float32))
    return np.stack(dedup, axis=0) if dedup else np.empty((0, 3), dtype=np.float32)


def _sample_plateau_pixels(oklab: np.ndarray, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresh = float(np.percentile(grad, 72.0))
    mask = grad <= max(0.012, min(thresh, 0.045))
    if float(np.mean(mask)) < 0.15:
        mask = grad <= float(np.percentile(grad, 50.0))
    pts = oklab[mask]
    if pts.shape[0] > 16384:
        pts = pts[:: max(1, pts.shape[0] // 16384)]
    return pts, mask


def _assign_pixels(
    oklab: np.ndarray, centers: np.ndarray, collinear_unmixing: bool
) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = oklab.shape
    flat = oklab.reshape(-1, 3)
    k = centers.shape[0]
    dists = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=-1)
    nearest = np.argmin(dists, axis=1)
    if not collinear_unmixing or k < 2:
        return nearest.reshape(h, w).astype(np.int32), np.zeros((h, w), dtype=np.float32)

    order = np.argsort(dists, axis=1)
    i0, i1 = order[:, 0], order[:, 1]
    c0, c1 = centers[i0], centers[i1]
    v = c1 - c0
    vv = np.maximum(np.sum(v * v, axis=1), 1e-8)
    alpha = np.clip(np.sum((flat - c0) * v, axis=1) / vv, 0.0, 1.0)
    proj = c0 + alpha[:, None] * v
    perp = np.linalg.norm(flat - proj, axis=1)
    d0 = dists[np.arange(flat.shape[0]), i0]
    mix_mask = (d0 > 0.025) & (perp < 0.055)
    labels = np.where(mix_mask & (alpha > 0.5), i1, i0).reshape(h, w).astype(np.int32)
    alpha_out = np.where(mix_mask, alpha, 0.0).reshape(h, w).astype(np.float32)
    return labels, alpha_out


def quantize_oklab_regions(
    image_srgb: np.ndarray,
    *,
    max_colors: int = 0,
    num_colors: int = 0,
    min_area_px: int = 8,
    profile_config: VectorProfileConfig | None = None,
) -> OklabQuantizationResult:
    """Partition image via profile-aware Oklab quantization and speckle absorption."""
    oklab_raw = srgb_to_oklab(to_srgb_float(image_srgb))
    grad = compute_gradient_mag(oklab_raw)
    if profile_config is not None:
        mode = profile_config.name
        stats: dict[str, float] = {"profile_driven": 1.0}
        use_plateau = profile_config.plateau_sampling
        use_unmix = profile_config.collinear_unmixing
        use_extrema = profile_config.extremum_anchoring
        merge_de = profile_config.merge_delta_e
        k_req = max_colors if max_colors > 0 else (
            num_colors if num_colors > 0 else profile_config.max_colors
        )
        eff_min_area = min_area_px if min_area_px > 0 else profile_config.min_area_px
        guard = profile_config.speckle_contrast_guard
        protect_strokes = profile_config.protect_elongated_strokes
        work = oklab_raw if use_plateau else guided_smooth_oklab(oklab_raw)
    else:
        mode, stats = classify_content_complexity(oklab_raw, grad)
        k_req = max_colors if max_colors > 0 else num_colors
        use_plateau, use_unmix = True, True
        use_extrema = mode != "flat_graphic"
        merge_de = 0.035 if k_req <= 0 else 0.0
        eff_min_area, guard, protect_strokes = min_area_px, 0.0, False
        work = oklab_raw if mode == "flat_graphic" else guided_smooth_oklab(oklab_raw)

    work_grad = grad if use_plateau else compute_gradient_mag(work)
    if use_plateau:
        sample_pts, sample_mask = _sample_plateau_pixels(work, work_grad)
    else:
        flat = work.reshape(-1, 3)
        sample_pts = flat[:: max(1, flat.shape[0] // 16384)]
        sample_mask = np.ones(work.shape[:2], dtype=bool)

    seeds = _extract_extremum_seeds(work, work_grad) if use_extrema else None
    k = max(2, k_req) if k_req > 0 else (8 if mode == "flat_graphic" else 24)
    centers = _kmeans_pp_oklab(sample_pts, k, seed_pts=seeds)
    if merge_de > 0.0 and (profile_config is not None or k_req <= 0):
        centers = _merge_close_centers(centers, sample_pts, merge_de)

    label_map, alpha_field = _assign_pixels(work, centers, use_unmix)
    label_map = absorb_speckles(
        label_map, centers, eff_min_area, contrast_guard=guard, protect_elongated=protect_strokes
    )
    palette_srgb = oklab_to_srgb_uint8(centers)
    stats["palette_colors"] = float(palette_srgb.shape[0])
    stats["plateau_ratio"] = float(np.mean(sample_mask))
    return OklabQuantizationResult(
        label_map=label_map,
        palette_srgb=palette_srgb,
        alpha_field=alpha_field,
        mode=mode,
        stats=stats,
    )


quantize_image_oklab = quantize_oklab_regions
_to_srgb_float = to_srgb_float
_srgb_to_oklab = srgb_to_oklab
_oklab_to_srgb_uint8 = oklab_to_srgb_uint8
