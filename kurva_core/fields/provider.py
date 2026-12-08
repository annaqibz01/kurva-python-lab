"""Protocol and validation base for 11-channel fp16 perception field providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from kurva_core.fields.schema import FIELD_DTYPE, FieldTensorSpec


@runtime_checkable
class PerceptionFieldProvider(Protocol):
    """Contract for Stage 1 perception field providers (PureGeometry or ONNX)."""

    def compute(
        self,
        image_srgb: np.ndarray,
        linear_rgb: np.ndarray,
        oklab: np.ndarray,
        blend_gamma: float,
        noise_sigma: float,
        edge_blur: float,
    ) -> np.ndarray:
        """Return a validated (H, W, 11) float16 perception field tensor."""
        ...


def validate_field_tensor(tensor: np.ndarray, height: int, width: int) -> np.ndarray:
    """Cast to float16 if needed and validate against FieldTensorSpec."""
    arr = np.asarray(tensor, dtype=FIELD_DTYPE)
    FieldTensorSpec(height=height, width=width).validate(arr)
    return arr


__all__ = ["PerceptionFieldProvider", "validate_field_tensor"]
