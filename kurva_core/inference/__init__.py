"""Inference package: Presets, 20f profile router, and Oklab palette finder."""

from __future__ import annotations

from kurva_core.inference.oklab_quantizer import (
    PaletteResult,
    detect_histogram_peaks,
    extract_62_palette_features,
    quantize_image_oklab,
    quantize_oklab_regions,
    select_optimal_k,
)
from kurva_core.inference.profile_presets import (
    PRESET_NAMES,
    PRESETS,
    EngineParameters,
    OptimizerPhaseSettings,
    apply_custom_sliders,
    get_preset_by_index,
    get_profile_preset,
    resolve_profile_config,
)
from kurva_core.inference.profile_router import (
    OnnxProfileDetector,
    ProfileClassification,
    SmartProfileRouter,
    classify_image_profile,
    extract_20_profile_features,
)

__all__ = [
    "EngineParameters",
    "OnnxProfileDetector",
    "OptimizerPhaseSettings",
    "PRESETS",
    "PRESET_NAMES",
    "PaletteResult",
    "ProfileClassification",
    "SmartProfileRouter",
    "apply_custom_sliders",
    "classify_image_profile",
    "detect_histogram_peaks",
    "extract_20_profile_features",
    "extract_62_palette_features",
    "get_preset_by_index",
    "get_profile_preset",
    "quantize_image_oklab",
    "quantize_oklab_regions",
    "resolve_profile_config",
    "select_optimal_k",
]
