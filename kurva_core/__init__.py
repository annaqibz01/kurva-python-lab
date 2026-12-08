"""Canonical Kurva v3.1 core package."""

from __future__ import annotations

from kurva_core.color import (
    DualColorSpace,
    compute_active_tile_mask,
    estimate_blend_gamma,
    estimate_edge_blur,
    estimate_noise_sigma,
    linear_rgb_to_oklab,
    linear_to_srgb,
    oklab_delta_e,
    oklab_to_linear_rgb,
    preprocess_dual_space,
    recover_subpixel_stroke,
    srgb_to_linear,
)
from kurva_core.fields import (
    CHANNEL_NAMES,
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    SUBPIXEL_GRID_SCALE,
    UDF_TRUNCATION_PX,
    FieldTensorSpec,
    PerceptionFieldProvider,
    PureGeometryProvider,
    SchemaMismatchError,
    validate_field_tensor,
)
from kurva_core.pipeline import PipelineConfig, PipelineResult, vectorize_pure_geometry

__all__ = [
    "CHANNEL_NAMES",
    "DualColorSpace",
    "FEATURE_SCHEMA_VERSION",
    "FIELD_DTYPE",
    "FIELD_NUM_CHANNELS",
    "FieldTensorSpec",
    "PerceptionFieldProvider",
    "PipelineConfig",
    "PipelineResult",
    "PureGeometryProvider",
    "SUBPIXEL_GRID_SCALE",
    "SchemaMismatchError",
    "UDF_TRUNCATION_PX",
    "validate_field_tensor",
    "vectorize_pure_geometry",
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
