"""Analytical 11-channel continuous perception field (v3-PureGeometry)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    sobel,
)

from kurva_core.fields.provider import validate_field_tensor
from kurva_core.fields.schema import FIELD_DTYPE, FIELD_NUM_CHANNELS, UDF_TRUNCATION_PX

_NEIGHBOR_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)


def _oklab_gradients(oklab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute perceptual Oklab directional gradients (gx, gy, magnitude)."""
    lab = np.asarray(oklab, dtype=np.float64)
    gx_sq = np.zeros(lab.shape[:2], dtype=np.float64)
    gy_sq = np.zeros(lab.shape[:2], dtype=np.float64)
    gx_dom = np.zeros(lab.shape[:2], dtype=np.float64)
    gy_dom = np.zeros(lab.shape[:2], dtype=np.float64)
    for ch in range(lab.shape[2]):
        gx = sobel(lab[..., ch], axis=1) / 8.0
        gy = sobel(lab[..., ch], axis=0) / 8.0
        gx_sq += gx * gx
        gy_sq += gy * gy
        if ch == 0:
            gx_dom, gy_dom = gx, gy
    mag = np.sqrt(gx_sq + gy_sq)
    return gx_dom, gy_dom, mag


def _subpixel_edge_ridge(grad_mag: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract non-maximum suppressed edge mask and sub-pixel corner offset."""
    max_3x3 = maximum_filter(grad_mag, size=3, mode="nearest")
    ridge = (grad_mag >= threshold) & (grad_mag >= 0.92 * max_3x3)
    if not np.any(ridge):
        return ridge, np.zeros_like(grad_mag)

    # Parabolic sub-pixel refinement along dominant axis
    gx = np.abs(sobel(grad_mag, axis=1))
    gy = np.abs(sobel(grad_mag, axis=0))
    horiz = gx >= gy
    left = np.roll(grad_mag, 1, axis=1)
    right = np.roll(grad_mag, -1, axis=1)
    up = np.roll(grad_mag, 1, axis=0)
    down = np.roll(grad_mag, -1, axis=0)

    denom_h = 2.0 * (left - 2.0 * grad_mag + right)
    denom_v = 2.0 * (up - 2.0 * grad_mag + down)
    safe_h = np.where(np.abs(denom_h) > 1e-8, denom_h, 1.0)
    safe_v = np.where(np.abs(denom_v) > 1e-8, denom_v, 1.0)
    off_h = np.where(np.abs(denom_h) > 1e-8, (left - right) / safe_h, 0.0)
    off_v = np.where(np.abs(denom_v) > 1e-8, (up - down) / safe_v, 0.0)
    offset = np.clip(np.where(horiz, off_h, off_v), -0.5, 0.5)
    return ridge, np.where(ridge, np.abs(offset), 0.0)


def _compute_polyvector_field(
    gx: np.ndarray,
    gy: np.ndarray,
    grad_mag: np.ndarray,
    corner_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 4-PolyVector (c0, c2) encoding tangent pairs {+u,-u,+v,-v}."""
    jxx = gaussian_filter(gx * gx, sigma=1.2)
    jxy = gaussian_filter(gx * gy, sigma=1.2)
    jyy = gaussian_filter(gy * gy, sigma=1.2)

    trace = jxx + jyy
    diff = jxx - jyy
    angle_grad = 0.5 * np.arctan2(2.0 * jxy, diff)
    # Tangent is orthogonal to gradient direction
    theta_u = angle_grad + 0.5 * np.pi
    u = np.cos(theta_u) + 1j * np.sin(theta_u)
    u2 = u * u

    # Blend between parallel v=u (c2=-2u^2, c0=u^4) and orthogonal v=iu (c2=0, c0=-u^4)
    w_orth = np.clip(corner_prob, 0.0, 1.0)
    v2 = (1.0 - 2.0 * w_orth) * u2
    c0 = u2 * v2
    c2 = -(u2 + v2)

    # Diffuse smoothly across the 4.5 px band weighted by gradient energy
    weight = np.clip(grad_mag + 0.02 * np.sqrt(np.maximum(trace, 0.0)), 1e-4, None)
    denom = np.maximum(gaussian_filter(weight, sigma=1.8), 1e-6)
    c0_smooth = (
        gaussian_filter(c0.real * weight, sigma=1.8)
        + 1j * gaussian_filter(c0.imag * weight, sigma=1.8)
    ) / denom
    c2_smooth = (
        gaussian_filter(c2.real * weight, sigma=1.8)
        + 1j * gaussian_filter(c2.imag * weight, sigma=1.8)
    ) / denom
    return c0_smooth.real, c0_smooth.imag, c2_smooth.real, c2_smooth.imag


def _compute_structure_probabilities(
    gx: np.ndarray,
    gy: np.ndarray,
    grad_mag: np.ndarray,
    ridge: np.ndarray,
    oklab_l: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute prob_c0, prob_junc_deg3, prob_endpoint, and under-sampling map (usm)."""
    jxx = gaussian_filter(gx * gx, sigma=1.1)
    jxy = gaussian_filter(gx * gy, sigma=1.1)
    jyy = gaussian_filter(gy * gy, sigma=1.1)
    trace = jxx + jyy
    det = jxx * jyy - jxy * jxy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    lam_min = 0.5 * (trace - disc)
    lam_max = 0.5 * (trace + disc)

    scale = max(float(np.percentile(lam_max, 99.0)), 1e-5)
    shi_tomasi = np.clip(lam_min / (0.15 * scale + 1e-6), 0.0, 1.0)
    harris = np.clip((det - 0.04 * trace * trace) / (0.04 * scale * scale + 1e-8), 0.0, 1.0)
    prob_c0 = np.clip(0.6 * shi_tomasi + 0.4 * harris, 0.0, 1.0)

    # Ridge topology neighbor counts for junctions (deg >= 3) and endpoints (deg == 1)
    nb_count = convolve(ridge.astype(np.int32), _NEIGHBOR_KERNEL, mode="constant", cval=0)
    iso_ratio = np.where(lam_max > 1e-6, lam_min / (lam_max + 1e-6), 0.0)
    deg3_raw = (ridge & (nb_count >= 3)) | (
        binary_dilation(ridge, iterations=1) & (iso_ratio > 0.35)
    )
    prob_junc_deg3 = np.clip(
        0.5 * gaussian_filter(deg3_raw.astype(np.float64), sigma=0.8) + 0.5 * prob_c0 * iso_ratio,
        0.0,
        1.0,
    )

    # Under-sampling map: thin 0.6-1.5 px strokes have strong 2nd derivative relative to 1st
    lap = np.abs(gaussian_filter(oklab_l, sigma=0.5) - gaussian_filter(oklab_l, sigma=1.4))
    usm = np.clip(lap / (0.12 + 0.5 * grad_mag), 0.0, 1.0)
    usm = np.where(grad_mag > 0.015, usm, 0.0)

    ep_raw = ridge & (nb_count <= 1) & (usm > 0.15)
    prob_endpoint = np.clip(gaussian_filter(ep_raw.astype(np.float64), sigma=0.7), 0.0, 1.0)
    return prob_c0, prob_junc_deg3, prob_endpoint, usm


class PureGeometryProvider:
    """Analytical Stage 1 perception field generator requiring zero ML weights."""

    def __init__(self, edge_threshold: float = 0.035) -> None:
        self.edge_threshold = edge_threshold

    def compute(
        self,
        image_srgb: np.ndarray,
        linear_rgb: np.ndarray,
        oklab: np.ndarray,
        blend_gamma: float,
        noise_sigma: float,
        edge_blur: float,
    ) -> np.ndarray:
        """Compute the calibrated (H, W, 11) float16 perception field."""
        del image_srgb, linear_rgb, blend_gamma
        h, w = oklab.shape[:2]
        gx, gy, grad_mag = _oklab_gradients(oklab)
        adaptive_thresh = max(self.edge_threshold, 2.5 * float(noise_sigma))
        ridge, sub_off = _subpixel_edge_ridge(grad_mag, adaptive_thresh)

        if np.any(ridge):
            edt = distance_transform_edt(~ridge)
            udf = np.where(ridge, sub_off, edt)
        else:
            udf = np.full((h, w), UDF_TRUNCATION_PX, dtype=np.float64)
        udf = np.clip(udf, 0.0, UDF_TRUNCATION_PX)

        prob_c0, prob_junc_deg3, prob_endpoint, usm = _compute_structure_probabilities(
            gx, gy, grad_mag, ridge, oklab[..., 0]
        )
        re_c0, im_c0, re_c2, im_c2 = _compute_polyvector_field(gx, gy, grad_mag, prob_c0)

        noise_floor = max(0.015, 2.0 * float(noise_sigma))
        alpha_edge = np.clip((grad_mag - 0.5 * noise_floor) / (0.12 + noise_floor), 0.0, 1.0)
        base_sigma = max(0.05, 0.22 * float(edge_blur) + 1.5 * float(noise_sigma))
        sigma_pos = np.clip(base_sigma / (0.25 + 0.75 * alpha_edge), 0.04, 2.5)

        field = np.empty((h, w, FIELD_NUM_CHANNELS), dtype=FIELD_DTYPE)
        channels = (
            udf,
            re_c0,
            im_c0,
            re_c2,
            im_c2,
            prob_c0,
            prob_junc_deg3,
            prob_endpoint,
            usm,
            alpha_edge,
            sigma_pos,
        )
        for idx, arr in enumerate(channels):
            field[..., idx] = arr.astype(FIELD_DTYPE)
        return validate_field_tensor(field, h, w)


__all__ = ["PureGeometryProvider"]
