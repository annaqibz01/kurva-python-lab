"""Stage 2 exact Shewchuk predicates, watershed, region merging, and DCEL."""

from __future__ import annotations

from kurva_core.topology.dcel import DCEL, Face, HalfEdge, Vertex, build_dcel
from kurva_core.topology.predicates import (
    incircle,
    orient2d,
    polygon_signed_area,
    segments_properly_intersect,
    snap_coord,
    snap_point,
)
from kurva_core.topology.regions import (
    MergedRegions,
    RegionBoundaryChain,
    build_merged_regions,
)
from kurva_core.topology.watershed import WatershedResult, run_field_guided_watershed

__all__ = [
    "DCEL",
    "Face",
    "HalfEdge",
    "MergedRegions",
    "RegionBoundaryChain",
    "Vertex",
    "WatershedResult",
    "build_dcel",
    "build_merged_regions",
    "incircle",
    "orient2d",
    "polygon_signed_area",
    "run_field_guided_watershed",
    "segments_properly_intersect",
    "snap_coord",
    "snap_point",
]
