"""Deterministic synthetic benchmark datasets for Preset 1, Preset 2, and Preset 3."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

U8Array = NDArray[np.uint8]


def make_logo_non_aa(size: int = 32) -> U8Array:
    """Sharp geometric diamond + diagonal emblem (Preset 1: Logo Non-AA)."""
    img = np.full((size, size, 4), [255, 255, 255, 255], dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    diamond = (np.abs(xx - c) + np.abs(yy - c)) <= (size * 0.34)
    img[diamond] = [20, 45, 165, 255]
    inner = (np.abs(xx - c) <= size * 0.09) & (np.abs(yy - c) <= size * 0.09)
    img[inner] = [245, 185, 20, 255]
    return img


def make_logo_aa(size: int = 32) -> U8Array:
    """Anti-aliased concentric ring badge with compound hole (Preset 2: Logo AA)."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = np.hypot(xx - c, yy - c)
    outer_r = size * 0.38
    inner_r = size * 0.18
    cov = np.clip(outer_r + 0.5 - r, 0.0, 1.0) * np.clip(r - inner_r + 0.5, 0.0, 1.0)
    bg = np.array([255.0, 255.0, 255.0, 255.0])
    fg = np.array([15.0, 130.0, 110.0, 255.0])
    rgba = cov[..., None] * fg + (1.0 - cov[..., None]) * bg
    return np.clip(np.round(rgba), 0, 255).astype(np.uint8)


def make_photo_halo(size: int = 32) -> U8Array:
    """Smooth gradient with synthetic JPEG-like halo transition (Preset 3: Photo)."""
    yy, xx = np.mgrid[0:size, 0:size]
    t_x = xx / max(1, size - 1)
    t_y = yy / max(1, size - 1)
    r = 40.0 + 180.0 * t_x
    g = 60.0 + 150.0 * t_y
    b = 180.0 - 110.0 * t_x
    ring = np.exp(-((np.hypot(xx - size * 0.5, yy - size * 0.5) - size * 0.25) ** 2) / 6.0)
    r = np.clip(r + 35.0 * ring, 0, 255)
    g = np.clip(g - 20.0 * ring, 0, 255)
    img = np.stack([r, g, b, np.full_like(r, 255.0)], axis=-1)
    return np.round(img).astype(np.uint8)
