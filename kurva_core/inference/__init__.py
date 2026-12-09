"""Phase 4 hybrid ONNX inference, sparse tiling, Oklab refinement, and budget control."""

from __future__ import annotations

from kurva_core.inference.budget_governor import AnytimeBudgetGovernor, BudgetReport
from kurva_core.inference.oklab_refiner import (
    OklabResidualRefiner,
    RefinementResult,
    ResidualTile,
    compute_oklab_delta_e_map,
)
from kurva_core.inference.onnx_provider import (
    OnnxHybridProvider,
    OnnxRunner,
    normalize_input_batch,
    validate_manifest,
)
from kurva_core.inference.sparse_tiling import (
    DualResolutionSparseTiler,
    SparseTilingResult,
    TileBox,
    hann_window_2d,
)

__all__ = [
    "AnytimeBudgetGovernor",
    "BudgetReport",
    "DualResolutionSparseTiler",
    "OklabResidualRefiner",
    "OnnxHybridProvider",
    "OnnxRunner",
    "RefinementResult",
    "ResidualTile",
    "SparseTilingResult",
    "TileBox",
    "compute_oklab_delta_e_map",
    "hann_window_2d",
    "normalize_input_batch",
    "validate_manifest",
]
