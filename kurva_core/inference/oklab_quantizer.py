"""Adaptive perceptual Oklab quantizer with interior plateau sampling and unmixing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(slots=True)
class OklabQuantizationResult:
    """Deterministic perceptual color partition and sub-pixel unmixing result."""

    label_map: np.ndarray
    palette_srgb: np.ndarray
    alpha_field: np.ndarray
    mode: str
    stats: dict[str, float]


def _to_srgb_float(image_srgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_srgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, >=3) image, got {arr.shape}")
    rgb = arr[..., :3].astype(np.float32)
    if arr.dtype == np.uint8 or rgb.max() > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _srgb_to_oklab(srgb_f: np.ndarray) -> np.ndarray:
    lin = np.where(srgb_f <= 0.04045, srgb_f / 12.92, ((srgb_f + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_c = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m_c = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s_c = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_o = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_o], axis=-1).astype(np.float32)


def _oklab_to_srgb_uint8(oklab_centers: np.ndarray) -> np.ndarray:
    L, a, b_o = oklab_centers[:, 0], oklab_centers[:, 1], oklab_centers[:, 2]
    l_c = (L + 0.3963377774 * a + 0.2158037573 * b_o) ** 3
    m_c = (L - 0.1055613458 * a - 0.0638541728 * b_o) ** 3
    s_c = (L - 0.0894841775 * a - 1.2914855480 * b_o) ** 3
    r = 4.0767416621 * l_c - 3.3077115913 * m_c + 0.2309699292 * s_c
    g = -1.2684380046 * l_c + 2.6097574011 * m_c - 0.3413193965 * s_c
    b = -0.0041960863 * l_c - 0.7034186147 * m_c + 1.7076147010 * s_c
    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _compute_gradient_mag(oklab: np.ndarray) -> np.ndarray:
    gx = np.zeros(oklab.shape[:2], dtype=np.float32)
    gy = np.zeros(oklab.shape[:2], dtype=np.float32)
    gx[:, :-1] = np.linalg.norm(oklab[:, 1:] - oklab[:, :-1], axis=-1)
    gy[:-1, :] = np.linalg.norm(oklab[1:, :] - oklab[:-1, :], axis=-1)
    return np.maximum(gx, gy)


def classify_content_complexity(
    oklab: np.ndarray, grad: np.ndarray
) -> tuple[str, dict[str, float]]:
    """Classify image as flat_graphic or photo from Oklab gradient & bin density."""
    grad_energy = float(np.mean(grad))
    flat_ratio = float(np.mean(grad < 0.015))
    q = np.round(oklab * np.array([24.0, 28.0, 28.0], dtype=np.float32)).astype(np.int32)
    packed = (q[..., 0] + 64) * 16384 + (q[..., 1] + 64) * 128 + (q[..., 2] + 64)
    step = max(1, int(np.sqrt(packed.size / 16384)))
    unique_bins = int(np.unique(packed[::step, ::step]).size)
    mode = "flat_graphic" if (flat_ratio > 0.72 and unique_bins < 90) else "photo"
    return mode, {
        "grad_energy": grad_energy,
        "flat_ratio": flat_ratio,
        "unique_bins": float(unique_bins),
    }


def _guided_smooth_oklab(oklab: np.ndarray, radius: int = 2, eps: float = 0.0025) -> np.ndarray:
    win = 2 * radius + 1
    out = np.empty_like(oklab)
    for c in range(3):
        p = oklab[..., c]
        mean_p = ndimage.uniform_filter(p, size=win, mode="reflect")
        mean_pp = ndimage.uniform_filter(p * p, size=win, mode="reflect")
        var_p = np.maximum(mean_pp - mean_p * mean_p, 0.0)
        a_k = var_p / (var_p + eps)
        b_k = (1.0 - a_k) * mean_p
        out[..., c] = (
            ndimage.uniform_filter(a_k, size=win, mode="reflect") * p
            + ndimage.uniform_filter(b_k, size=win, mode="reflect")
        )
    return out


def _kmeans_pp_oklab(pts: np.ndarray, k: int, max_iters: int = 12) -> np.ndarray:
    n = pts.shape[0]
    if n <= k:
        return pts.copy()
    step = max(1, n // 4096)
    sub = pts[::step]
    centers = [sub[int(np.argmin(sub[:, 0]))]]
    d2 = np.sum((sub - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        idx = int(np.argmax(d2))
        centers.append(sub[idx])
        d2 = np.minimum(d2, np.sum((sub - centers[-1]) ** 2, axis=1))
    c_arr = np.stack(centers, axis=0).astype(np.float32)
    for _ in range(max_iters):
        dists = np.sum((sub[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        new_c = c_arr.copy()
        for idx in range(k):
            mask = labels == idx
            if np.any(mask):
                new_c[idx] = np.mean(sub[mask], axis=0)
        if np.max(np.linalg.norm(new_c - c_arr, axis=1)) < 1e-4:
            c_arr = new_c
            break
        c_arr = new_c
    return c_arr


def _merge_close_clusters(
    centers: np.ndarray, weights: np.ndarray, merge_delta_e: float = 0.035
) -> np.ndarray:
    c_list = [c.copy() for c in centers]
    w_list = [float(w) for w in weights]
    while len(c_list) > 1:
        arr = np.stack(c_list, axis=0)
        dmat = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        flat_idx = int(np.argmin(dmat))
        i, j = divmod(flat_idx, len(c_list))
        if dmat[i, j] >= merge_delta_e:
            break
        wi, wj = w_list[i], w_list[j]
        merged = (c_list[i] * wi + c_list[j] * wj) / max(wi + wj, 1e-6)
        hi, lo = max(i, j), min(i, j)
        c_list[lo] = merged
        w_list[lo] = wi + wj
        c_list.pop(hi)
        w_list.pop(hi)
    return np.stack(c_list, axis=0).astype(np.float32)


def _sample_plateau_pixels(oklab: np.ndarray, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresh = min(0.035, float(np.percentile(grad, 65)))
    plateau_mask = grad <= thresh
    if float(np.mean(plateau_mask)) < 0.05:
        plateau_mask = grad <= float(np.percentile(grad, 40))
    pts = oklab[plateau_mask]
    if pts.shape[0] < 16:
        pts = oklab.reshape(-1, 3)
    return pts, plateau_mask


def _cluster_plateau(pts: np.ndarray, mode: str, max_colors: int) -> np.ndarray:
    if max_colors > 0:
        return _kmeans_pp_oklab(pts, max_colors, max_iters=14)
    if mode == "flat_graphic":
        q = np.round(pts * 20.0).astype(np.int32)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(-counts)[:32]
        raw_c = np.stack([np.mean(pts[inv == idx], axis=0) for idx in order], axis=0)
        raw_w = counts[order].astype(np.float32)
        return _merge_close_clusters(raw_c, raw_w, merge_delta_e=0.035)
    k = min(32, max(12, min(24, int(np.sqrt(pts.shape[0]) // 8) + 12)))
    centers = _kmeans_pp_oklab(pts, k)
    dists = np.sum((pts[:: max(1, pts.shape[0] // 4096), None, :] - centers[None, :, :]) ** 2, -1)
    counts = np.bincount(np.argmin(dists, axis=1), minlength=k).astype(np.float32)
    keep = counts > 0
    return _merge_close_clusters(centers[keep], counts[keep], merge_delta_e=0.035)


def _unmix_collinear_pixels(
    oklab: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = oklab.shape
    flat = oklab.reshape(-1, 3)
    k = centers.shape[0]
    if k == 1:
        return np.zeros((h, w), dtype=np.int32), np.zeros((h, w), dtype=np.float32)
    dists = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=-1)
    order = np.argpartition(dists, kth=min(1, k - 1), axis=1)
    i0 = order[:, 0]
    i1 = order[:, 1]
    c0 = centers[i0]
    c1 = centers[i1]
    vec = c1 - c0
    denom = np.sum(vec * vec, axis=1) + 1e-12
    t = np.clip(np.sum((flat - c0) * vec, axis=1) / denom, 0.0, 1.0)
    perp = np.linalg.norm(flat - (c0 + t[:, None] * vec), axis=1)
    collinear = perp < 0.08
    labels = np.where(collinear & (t > 0.5), i1, i0).astype(np.int32)
    alpha = np.where(collinear, np.minimum(t, 1.0 - t), 0.0).astype(np.float32)
    return labels.reshape(h, w), alpha.reshape(h, w)


def _absorb_speckles(label_map: np.ndarray, min_area_px: int) -> np.ndarray:
    if min_area_px <= 1:
        return label_map
    out = label_map.copy()
    h, w = out.shape
    for lbl in np.unique(label_map):
        comp_map, n_comp = ndimage.label(out == lbl)
        if n_comp == 0:
            continue
        counts = np.bincount(comp_map.ravel())
        slices = ndimage.find_objects(comp_map)
        for cid in range(1, n_comp + 1):
            if counts[cid] >= min_area_px or slices[cid - 1] is None:
                continue
            ys, xs = slices[cid - 1]
            y0, y1 = max(0, ys.start - 1), min(h, ys.stop + 1)
            x0, x1 = max(0, xs.start - 1), min(w, xs.stop + 1)
            mask = comp_map[y0:y1, x0:x1] == cid
            dilated = ndimage.binary_dilation(mask) & ~mask
            nbrs = out[y0:y1, x0:x1][dilated]
            nbrs = nbrs[nbrs != lbl]
            if nbrs.size > 0:
                out[y0:y1, x0:x1][mask] = Counter(nbrs.tolist()).most_common(1)[0][0]
    return out


def quantize_oklab_regions(
    image_srgb: np.ndarray,
    *,
    max_colors: int = 0,
    num_colors: int = 0,
    min_area_px: int = 8,
) -> OklabQuantizationResult:
    """Partition image via interior plateau sampling and collinear Oklab unmixing."""
    k_req = max_colors if max_colors > 0 else num_colors
    oklab_raw = _srgb_to_oklab(_to_srgb_float(image_srgb))
    grad = _compute_gradient_mag(oklab_raw)
    mode, stats = classify_content_complexity(oklab_raw, grad)
    work = oklab_raw if mode == "flat_graphic" else _guided_smooth_oklab(oklab_raw)
    work_grad = grad if mode == "flat_graphic" else _compute_gradient_mag(work)
    plateau_pts, plateau_mask = _sample_plateau_pixels(work, work_grad)
    centers = _cluster_plateau(plateau_pts, mode, k_req)
    label_map, alpha_field = _unmix_collinear_pixels(work, centers)
    label_map = _absorb_speckles(label_map, min_area_px)
    palette_srgb = _oklab_to_srgb_uint8(centers)
    stats["palette_colors"] = float(palette_srgb.shape[0])
    stats["plateau_ratio"] = float(np.mean(plateau_mask))
    return OklabQuantizationResult(
        label_map=label_map,
        palette_srgb=palette_srgb,
        alpha_field=alpha_field,
        mode=mode,
        stats=stats,
    )
