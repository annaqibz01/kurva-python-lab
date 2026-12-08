"""Deterministic sRGB, Linear-RGB, and Oklab color-space conversions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Ottosson (2020) Linear sRGB -> LMS (M1) and LMS^(1/3) -> Oklab (M2) matrices.
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


@dataclass(frozen=True, slots=True)
class DualColorSpace:
    """Calibrated Linear-RGB and Oklab representation of an sRGB image."""

    linear_rgb: np.ndarray
    oklab: np.ndarray


def _normalize_srgb(image_srgb: np.ndarray) -> np.ndarray:
    """Convert uint8 or floating sRGB image to clipped [0, 1] float64."""
    arr = np.asarray(image_srgb)
    if arr.dtype == np.uint8:
        out = arr.astype(np.float64) / 255.0
    else:
        out = arr.astype(np.float64)
    return np.clip(out, 0.0, 1.0)


def srgb_to_linear(image_srgb: np.ndarray, dtype: np.dtype | type = np.float32) -> np.ndarray:
    """Convert IEC 61966-2-1 sRGB in [0, 1] or uint8 to Linear-RGB."""
    srgb = _normalize_srgb(image_srgb)
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )
    return linear.astype(dtype, copy=False)


def linear_to_srgb(image_linear: np.ndarray, dtype: np.dtype | type = np.float32) -> np.ndarray:
    """Convert Linear-RGB in [0, 1] to IEC 61966-2-1 sRGB."""
    lin = np.clip(np.asarray(image_linear, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        lin * 12.92,
        1.055 * np.power(lin, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(dtype, copy=False)


def linear_rgb_to_oklab(
    image_linear: np.ndarray, dtype: np.dtype | type = np.float32
) -> np.ndarray:
    """Convert Linear-RGB (..., 3) to Oklab (..., 3) using Ottosson (2020) matrices."""
    lin = np.asarray(image_linear, dtype=np.float64)
    lms = np.einsum("ij,...j->...i", _M1, lin)
    lms_cbrt = np.cbrt(lms)
    oklab = np.einsum("ij,...j->...i", _M2, lms_cbrt)
    return oklab.astype(dtype, copy=False)


def oklab_to_linear_rgb(
    image_oklab: np.ndarray, dtype: np.dtype | type = np.float32
) -> np.ndarray:
    """Convert Oklab (..., 3) back to Linear-RGB (..., 3)."""
    lab = np.asarray(image_oklab, dtype=np.float64)
    lms_cbrt = np.einsum("ij,...j->...i", _M2_INV, lab)
    lms = lms_cbrt * lms_cbrt * lms_cbrt
    lin = np.einsum("ij,...j->...i", _M1_INV, lms)
    return lin.astype(dtype, copy=False)


def oklab_delta_e(oklab_a: np.ndarray, oklab_b: np.ndarray) -> np.ndarray:
    """Compute Euclidean perceptual distance in Oklab space."""
    diff = np.asarray(oklab_a, dtype=np.float64) - np.asarray(oklab_b, dtype=np.float64)
    return np.sqrt(np.sum(diff * diff, axis=-1))


def preprocess_dual_space(
    image_srgb: np.ndarray, dtype: np.dtype | type = np.float32
) -> DualColorSpace:
    """Run Stage 0 dual color-space preprocessing returning Linear-RGB and Oklab."""
    linear_rgb = srgb_to_linear(image_srgb, dtype=dtype)
    oklab = linear_rgb_to_oklab(linear_rgb, dtype=dtype)
    return DualColorSpace(linear_rgb=linear_rgb, oklab=oklab)
