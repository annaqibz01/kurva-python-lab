"""Single source of truth for the 11-channel fp16 perception field tensor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_SCHEMA_VERSION: str = "3.1.0"
FIELD_NUM_CHANNELS: int = 11
FIELD_DTYPE: np.dtype = np.dtype(np.float16)
UDF_TRUNCATION_PX: float = 4.5
SUBPIXEL_GRID_SCALE: int = 256

CHANNEL_NAMES: tuple[str, ...] = (
    "udf",
    "poly_re_c0",
    "poly_im_c0",
    "poly_re_c2",
    "poly_im_c2",
    "prob_c0",
    "prob_junc_deg3",
    "prob_endpoint",
    "usm",
    "alpha_edge",
    "sigma_pos",
)


class SchemaMismatchError(RuntimeError):
    """Raised when a perception field tensor violates the v3.1 schema contract."""


@dataclass(frozen=True, slots=True)
class FieldTensorSpec:
    """Validation specification for a (H, W, 11) float16 perception field tensor."""

    height: int
    width: int
    schema_version: str = FEATURE_SCHEMA_VERSION

    def validate(self, tensor: np.ndarray) -> None:
        """Validate schema version, shape, and float16 dtype."""
        if self.schema_version != FEATURE_SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"Schema version mismatch: expected {FEATURE_SCHEMA_VERSION}, "
                f"got {self.schema_version}"
            )
        if not isinstance(tensor, np.ndarray):
            raise SchemaMismatchError(
                f"Expected numpy.ndarray, got {type(tensor).__name__}"
            )
        expected_shape = (self.height, self.width, FIELD_NUM_CHANNELS)
        if tensor.shape != expected_shape:
            raise SchemaMismatchError(
                f"Shape mismatch: expected {expected_shape}, got {tensor.shape}"
            )
        if tensor.dtype != FIELD_DTYPE:
            raise SchemaMismatchError(
                f"Dtype mismatch: expected {FIELD_DTYPE}, got {tensor.dtype}"
            )
