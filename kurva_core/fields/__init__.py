"""Perception field schema definitions."""

from __future__ import annotations

from kurva_core.fields.schema import (
    CHANNEL_NAMES,
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    SUBPIXEL_GRID_SCALE,
    UDF_TRUNCATION_PX,
    FieldTensorSpec,
    SchemaMismatchError,
)

__all__ = [
    "CHANNEL_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "FIELD_DTYPE",
    "FIELD_NUM_CHANNELS",
    "FieldTensorSpec",
    "SUBPIXEL_GRID_SCALE",
    "SchemaMismatchError",
    "UDF_TRUNCATION_PX",
]
