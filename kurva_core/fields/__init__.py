"""Perception field schema definitions."""

from __future__ import annotations

from kurva_core.fields.provider import PerceptionFieldProvider, validate_field_tensor
from kurva_core.fields.pure_geometry import PureGeometryProvider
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
    "PerceptionFieldProvider",
    "PureGeometryProvider",
    "SUBPIXEL_GRID_SCALE",
    "SchemaMismatchError",
    "UDF_TRUNCATION_PX",
    "validate_field_tensor",
]
