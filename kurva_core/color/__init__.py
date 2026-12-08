"""Stage 0 dual color-space conversions and sub-pixel signal estimators."""

from __future__ import annotations

from kurva_core.color.signal import (
    compute_active_tile_mask,
    estimate_blend_gamma,
    estimate_edge_blur,
    estimate_noise_sigma,
    recover_subpixel_stroke,
)
from kurva_core.color.spaces import (
    DualColorSpace,
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_linear_rgb,
    preprocess_dual_space,
    srgb_to_linear,
)

__all__ = [
    "DualColorSpace",
    "compute_active_tile_mask",
    "estimate_blend_gamma",
    "estimate_edge_blur",
    "estimate_noise_sigma",
    "linear_rgb_to_oklab",
    "linear_to_srgb",
    "oklab_delta_e",
    "oklab_to_linear_rgb",
    "preprocess_dual_space",
    "recover_subpixel_stroke",
    "srgb_to_linear",
]
