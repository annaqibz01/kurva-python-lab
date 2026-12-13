"""Color spaces, premultiplied RGBA, and Stage 0 signal maps."""

from __future__ import annotations

from kurva_core.color.signal import (
    EdgeImage,
    SignalImage,
    compute_active_tile_mask,
    compute_edge_image,
    compute_signal_image,
    estimate_blend_gamma,
    estimate_edge_blur,
    estimate_noise_sigma,
    gaussian_blur_5x5,
    recover_subpixel_stroke,
)
from kurva_core.color.spaces import (
    DualColorSpace,
    downsample_nearest_center,
    flatten_alpha_background,
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_linear_rgb,
    preprocess_dual_space,
    srgb_to_linear,
    to_premultiplied_rgba,
)

__all__ = [
    "DualColorSpace",
    "EdgeImage",
    "SignalImage",
    "compute_active_tile_mask",
    "compute_edge_image",
    "compute_signal_image",
    "downsample_nearest_center",
    "estimate_blend_gamma",
    "estimate_edge_blur",
    "estimate_noise_sigma",
    "flatten_alpha_background",
    "gaussian_blur_5x5",
    "linear_rgb_to_oklab",
    "linear_to_srgb",
    "oklab_delta_e",
    "oklab_to_linear_rgb",
    "preprocess_dual_space",
    "recover_subpixel_stroke",
    "srgb_to_linear",
    "to_premultiplied_rgba",
]
