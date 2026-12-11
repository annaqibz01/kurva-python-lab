"""Vectorized forward sub-pixel PSF renderer for planar edge boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class BoundaryRibbon:
    """Active Oklab pixel ribbon surrounding a SharedEdge boundary."""

    pixel_xy: np.ndarray
    pixel_oklab: np.ndarray
    color_left: np.ndarray
    color_right: np.ndarray
    delta_e_ok: float
    data_weight: float
    smooth_scale: float


def _polyline_min_dist2(
    pixel_xy: np.ndarray, poly_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute squared distance and signed distance to a piecewise linear curve."""
    m, k = len(pixel_xy), len(poly_pts)
    if m == 0 or k < 2:
        zeros = np.zeros(m, dtype=np.float64)
        return zeros, zeros

    a, b = poly_pts[:-1], poly_pts[1:]
    ab = b - a
    len2 = np.sum(ab * ab, axis=1) + 1e-12
    n_left = np.stack([ab[:, 1], -ab[:, 0]], axis=1) / np.sqrt(len2)[:, None]

    best_d2 = np.full(m, np.inf, dtype=np.float64)
    best_sign = np.ones(m, dtype=np.float64)
    for s0 in range(0, len(a), 128):
        s1 = min(len(a), s0 + 128)
        a_c, ab_c, l2_c, nl_c = a[s0:s1], ab[s0:s1], len2[s0:s1], n_left[s0:s1]
        t = np.clip(
            np.sum((pixel_xy[:, None, :] - a_c[None, :, :]) * ab_c[None, :, :], axis=2)
            / l2_c[None, :],
            0.0,
            1.0,
        )
        delta = pixel_xy[:, None, :] - (a_c[None, :, :] + t[:, :, None] * ab_c[None, :, :])
        d2 = np.sum(delta * delta, axis=2)
        idx = np.argmin(d2, axis=1)
        row_idx = np.arange(m)
        min_d2 = d2[row_idx, idx]
        sign_c = np.where(np.sum(delta[row_idx, idx] * nl_c[idx], axis=1) >= 0.0, 1.0, -1.0)
        better = min_d2 < best_d2
        best_d2 = np.where(better, min_d2, best_d2)
        best_sign = np.where(better, sign_c, best_sign)
    return best_d2, best_sign * np.sqrt(np.maximum(best_d2, 0.0))


def signed_distance_to_polyline(pixel_xy: np.ndarray, poly_pts: np.ndarray) -> np.ndarray:
    """Return signed perpendicular distance from pixel centers to a piecewise curve."""
    _, signed = _polyline_min_dist2(pixel_xy, poly_pts)
    return signed


def evaluate_psf_coverage(signed_dist: np.ndarray, sigma: float = 0.55) -> np.ndarray:
    """Evaluate Gaussian PSF sub-pixel coverage w in [0, 1] via scipy.special.erf."""
    sig = max(float(sigma), 1e-3)
    return 0.5 * (1.0 + erf(signed_dist * (_INV_SQRT2 / sig)))


def compute_psf_data_energy(
    poly_pts: np.ndarray,
    ribbon: BoundaryRibbon,
    *,
    sigma: float = 0.55,
    charbonnier_eps: float = 0.02,
) -> float:
    """Compute robust Charbonnier Oklab residual energy over the active ribbon."""
    energy, _ = compute_psf_data_energy_and_grad(
        poly_pts, ribbon, sigma=sigma, charbonnier_eps=charbonnier_eps, compute_grad=False
    )
    return energy


def compute_psf_data_energy_and_grad(
    poly_pts: np.ndarray,
    ribbon: BoundaryRibbon,
    *,
    sigma: float = 0.55,
    charbonnier_eps: float = 0.02,
    compute_grad: bool = True,
) -> tuple[float, np.ndarray]:
    """Compute Charbonnier PSF Oklab residual and analytical gradient wrt poly_pts."""
    k, m = len(poly_pts), len(ribbon.pixel_xy)
    grad = np.zeros((k, 2), dtype=np.float64)
    if m == 0 or k < 2:
        return 0.0, grad

    a, b = poly_pts[:-1], poly_pts[1:]
    ab = b - a
    len2 = np.sum(ab * ab, axis=1) + 1e-12
    n_left = np.stack([ab[:, 1], -ab[:, 0]], axis=1) / np.sqrt(len2)[:, None]

    diff_pa = ribbon.pixel_xy[:, None, :] - a[None, :, :]
    t_all = np.clip(np.sum(diff_pa * ab[None, :, :], axis=2) / len2[None, :], 0.0, 1.0)
    delta_all = ribbon.pixel_xy[:, None, :] - (a[None, :, :] + t_all[:, :, None] * ab[None, :, :])
    d2_all = np.sum(delta_all * delta_all, axis=2)

    seg_idx = np.argmin(d2_all, axis=1)
    row_idx = np.arange(m)
    delta = delta_all[row_idx, seg_idx]
    t_best = t_all[row_idx, seg_idx]
    sign = np.where(np.sum(delta * n_left[seg_idx], axis=1) >= 0.0, 1.0, -1.0)
    dist = np.sqrt(np.maximum(d2_all[row_idx, seg_idx], 1e-12))
    signed_d = sign * dist

    sig = max(float(sigma), 1e-3)
    w = 0.5 * (1.0 + erf(signed_d * (_INV_SQRT2 / sig)))
    c_diff = ribbon.color_left - ribbon.color_right
    err = (w[:, None] * c_diff[None, :] + ribbon.color_right[None, :]) - ribbon.pixel_oklab
    denom = np.sqrt(np.sum(err * err, axis=1) + charbonnier_eps * charbonnier_eps)
    energy = float(ribbon.data_weight * np.sum(denom - charbonnier_eps))
    if not compute_grad:
        return energy, grad

    dw_ds = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (signed_d / sig) ** 2)
    d_e_ds = ribbon.data_weight * np.sum((err / denom[:, None]) * c_diff[None, :], axis=1) * dw_ds
    d_e_dproj = -(d_e_ds * sign / dist)[:, None] * delta
    np.add.at(grad[:-1], seg_idx, (1.0 - t_best)[:, None] * d_e_dproj)
    np.add.at(grad[1:], seg_idx, t_best[:, None] * d_e_dproj)
    return energy, grad


def compute_ribbon_weights(
    delta_e_ok: float,
    *,
    profile_name: str = "logo",
    photo_contrast_threshold: float = 0.12,
) -> tuple[float, float]:
    """Return (data_weight, smooth_scale) according to profile and edge contrast."""
    if profile_name in ("logo", "line_art"):
        return 1.0, 1.0
    if delta_e_ok >= photo_contrast_threshold:
        return 1.0, 1.0
    return 0.25, 4.0


def extract_boundary_ribbon(
    points: np.ndarray,
    oklab_image: np.ndarray,
    color_left: np.ndarray,
    color_right: np.ndarray,
    *,
    locked_junctions: set[tuple[int, int]] | None = None,
    junction_grid: np.ndarray | None = None,
    is_closed: bool = False,
    profile_name: str = "logo",
    photo_contrast_threshold: float = 0.12,
    ribbon_radius_px: float = 2.5,
    junction_exclusion_px: float = 1.5,
) -> BoundaryRibbon | None:
    """Extract active Oklab pixels within 2.5 px of an edge, excluding junctions."""
    if len(points) < 2:
        return None
    h, w, _ = oklab_image.shape
    c_left = np.asarray(color_left, dtype=np.float64)
    c_right = np.asarray(color_right, dtype=np.float64)
    delta_e_ok = float(np.linalg.norm(c_left - c_right))
    data_weight, smooth_scale = compute_ribbon_weights(
        delta_e_ok, profile_name=profile_name, photo_contrast_threshold=photo_contrast_threshold
    )
    pad = int(math.ceil(ribbon_radius_px)) + 1
    x0 = max(0, int(math.floor(float(np.min(points[:, 0])))) - pad)
    x1 = min(w, int(math.ceil(float(np.max(points[:, 0])))) + pad)
    y0 = max(0, int(math.floor(float(np.min(points[:, 1])))) - pad)
    y1 = min(h, int(math.ceil(float(np.max(points[:, 1])))) + pad)
    if x1 <= x0 or y1 <= y0:
        return None

    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    cand_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d2, _ = _polyline_min_dist2(cand_xy, points.astype(np.float64))
    keep = d2 <= (ribbon_radius_px * ribbon_radius_px)
    if not np.any(keep):
        return None
    cand_xy = cand_xy[keep]

    junc_pts: list[tuple[float, float]] = []
    if not is_closed:
        junc_pts.append((float(points[0, 0]), float(points[0, 1])))
        junc_pts.append((float(points[-1, 0]), float(points[-1, 1])))
    if junction_grid is not None:
        jx0, jx1 = max(0, x0 - 2), min(junction_grid.shape[1], x1 + 3)
        jy0, jy1 = max(0, y0 - 2), min(junction_grid.shape[0], y1 + 3)
        if jx1 > jx0 and jy1 > jy0:
            for ry, rx in np.argwhere(junction_grid[jy0:jy1, jx0:jx1]):
                junc_pts.append((float(jx0 + rx), float(jy0 + ry)))
    elif locked_junctions:
        for jx, jy in locked_junctions:
            if x0 - 2 <= jx <= x1 + 2 and y0 - 2 <= jy <= y1 + 2:
                junc_pts.append((float(jx), float(jy)))

    if junc_pts:
        j_arr = np.asarray(junc_pts, dtype=np.float64)
        min_j_d2 = np.min(np.sum((cand_xy[:, None, :] - j_arr[None, :, :]) ** 2, axis=2), axis=1)
        cand_xy = cand_xy[min_j_d2 > (junction_exclusion_px * junction_exclusion_px)]
    if len(cand_xy) < 3:
        return None

    px_i = np.clip(np.floor(cand_xy[:, 0]).astype(np.int32), 0, w - 1)
    py_i = np.clip(np.floor(cand_xy[:, 1]).astype(np.int32), 0, h - 1)
    return BoundaryRibbon(
        cand_xy, oklab_image[py_i, px_i].astype(np.float64),
        c_left, c_right, delta_e_ok, data_weight, smooth_scale,
    )


def slice_ribbon(
    ribbon: BoundaryRibbon | None, pts: np.ndarray, pad: float = 3.5
) -> BoundaryRibbon | None:
    """Restrict a BoundaryRibbon to pixels near a local span."""
    if ribbon is None or len(ribbon.pixel_xy) == 0:
        return None
    x0, y0 = float(np.min(pts[:, 0])) - pad, float(np.min(pts[:, 1])) - pad
    x1, y1 = float(np.max(pts[:, 0])) + pad, float(np.max(pts[:, 1])) + pad
    xy = ribbon.pixel_xy
    mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    if int(np.sum(mask)) < 3:
        return None
    return BoundaryRibbon(
        xy[mask], ribbon.pixel_oklab[mask], ribbon.color_left,
        ribbon.color_right, ribbon.delta_e_ok, ribbon.data_weight, ribbon.smooth_scale,
    )
