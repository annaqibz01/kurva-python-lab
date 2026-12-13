"""Color space conversions, premultiplied RGBA loading, and aliased downsampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class DualColorSpace:
    """Dual representation in linear RGB and perceptual Oklab."""

    linear_rgb: FloatArray
    oklab: FloatArray
    alpha: FloatArray
    premultiplied_rgba: FloatArray


def srgb_to_linear(srgb: FloatArray) -> FloatArray:
    """Convert sRGB [0, 1] to linear RGB [0, 1]."""
    arr = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


def linear_to_srgb(linear: FloatArray) -> FloatArray:
    """Convert linear RGB [0, 1] to sRGB [0, 1]."""
    arr = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(arr <= 0.0031308, arr * 12.92, 1.055 * np.power(arr, 1.0 / 2.4) - 0.055)


def linear_rgb_to_oklab(linear_rgb: FloatArray) -> FloatArray:
    """Convert linear RGB [..., 3] to Oklab [..., 3]."""
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_cr = np.cbrt(np.maximum(l_cone, 0.0))
    m_cr = np.cbrt(np.maximum(m_cone, 0.0))
    s_cr = np.cbrt(np.maximum(s_cone, 0.0))

    L = 0.2104542553 * l_cr + 0.7936177850 * m_cr - 0.0040720468 * s_cr
    a = 1.9779984951 * l_cr - 2.4285922050 * m_cr + 0.4505937099 * s_cr
    b_ch = 0.0259040371 * l_cr + 0.7827717662 * m_cr - 0.8086757660 * s_cr
    return np.stack([L, a, b_ch], axis=-1)


def oklab_to_linear_rgb(oklab: FloatArray) -> FloatArray:
    """Convert Oklab [..., 3] to linear RGB [..., 3]."""
    lab = np.asarray(oklab, dtype=np.float64)
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    l_cr = L + 0.3963377774 * a + 0.2158037573 * b_ch
    m_cr = L - 0.1055613458 * a - 0.0638541728 * b_ch
    s_cr = L - 0.0894841775 * a - 1.2914855480 * b_ch

    l_cone = l_cr * l_cr * l_cr
    m_cone = m_cr * m_cr * m_cr
    s_cone = s_cr * s_cr * s_cr

    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def oklab_delta_e(lab_a: FloatArray, lab_b: FloatArray) -> FloatArray:
    """Compute perceptual Euclidean distance in Oklab space."""
    diff = np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)
    return np.sqrt(np.sum(diff * diff, axis=-1))


def to_premultiplied_rgba(image: NDArray[np.uint8 | np.floating]) -> tuple[UInt8Array, FloatArray]:
    """Convert RGB/RGBA image to premultiplied RGBA uint8 [0, 255] and float64 [0, 1]."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 image, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if u8.shape[2] == 3:
        alpha = np.full((u8.shape[0], u8.shape[1], 1), 255, dtype=np.uint8)
        u8 = np.concatenate([u8, alpha], axis=2)

    a_u16 = u8[..., 3:4].astype(np.uint16)
    rgb_premul = (u8[..., :3].astype(np.uint16) * a_u16) // 255
    premul_u8 = np.concatenate([rgb_premul.astype(np.uint8), u8[..., 3:4]], axis=2)
    premul_f = premul_u8.astype(np.float64) / 255.0
    return premul_u8, premul_f


def flatten_alpha_background(
    premul_f: FloatArray,
    bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> FloatArray:
    """Flatten premultiplied RGBA [0, 1] over a solid background: C_flat = C_fg + (1 - a) * C_bg."""
    arr = np.asarray(premul_f, dtype=np.float64)
    alpha = arr[..., 3:4]
    bg = np.asarray(bg_rgb, dtype=np.float64).reshape(1, 1, 3)
    flat_rgb = np.clip(arr[..., :3] + (1.0 - alpha) * bg, 0.0, 1.0)
    ones = np.ones_like(alpha)
    return np.concatenate([flat_rgb, ones], axis=2)


def downsample_nearest_center(
    image: NDArray[np.uint8 | np.floating],
    max_pixels: int = 200_000,
    target_pixels: int = 150_000,
) -> NDArray[np.uint8 | np.floating]:
    """Nearest-center aliased downsampler triggered when W * H >= max_pixels."""
    h, w = image.shape[:2]
    if w * h < max_pixels:
        return image
    scale = float(np.sqrt(target_pixels / float(w * h)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    xs = np.clip(np.floor((np.arange(new_w) + 0.5) * (w / new_w)).astype(np.intp), 0, w - 1)
    ys = np.clip(np.floor((np.arange(new_h) + 0.5) * (h / new_h)).astype(np.intp), 0, h - 1)
    return image[np.ix_(ys, xs)]


def preprocess_dual_space(image: NDArray[np.uint8 | np.floating]) -> DualColorSpace:
    """Build DualColorSpace from an sRGB/RGBA image."""
    _, premul_f = to_premultiplied_rgba(image)
    alpha = premul_f[..., 3]
    safe_a = np.where(alpha > 1e-6, alpha, 1.0)[..., None]
    straight_srgb = np.where(alpha[..., None] > 1e-6, premul_f[..., :3] / safe_a, 0.0)
    linear_rgb = srgb_to_linear(straight_srgb)
    oklab = linear_rgb_to_oklab(linear_rgb)
    return DualColorSpace(
        linear_rgb=linear_rgb,
        oklab=oklab,
        alpha=alpha,
        premultiplied_rgba=premul_f,
    )
