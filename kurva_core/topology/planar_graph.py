"""Planar graph wrapper delegating to Stage 4 BoundaryTracer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from kurva_core.topology.dcel import BoundaryGraph, trace_boundary_graph

IntArray = NDArray[np.int32]
FloatArray = NDArray[np.float64]


def build_planar_graph(label_map: IntArray, image_f: FloatArray, decimate: bool = True) -> BoundaryGraph:
    """Build a BoundaryGraph from segmented pixel labels."""
    return trace_boundary_graph(label_map, image_f, decimate=decimate)
