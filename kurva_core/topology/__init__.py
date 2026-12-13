"""Topology package: Region merging, BoundaryTracer, sub-pixel de-blending, smoothing, and Bezier fitting."""

from __future__ import annotations

from kurva_core.topology.bezier_fitter import CubicBezierSegment, fit_region_beziers
from kurva_core.topology.curve_smoother import (
    extract_7node_corner_features,
    initialize_node_positions,
    puncture_corners,
    smooth_contours,
    smooth_planar_graph,
)
from kurva_core.topology.dcel import (
    STAIRCASE_PATTERNS,
    BoundaryGraph,
    build_dcel,
    pattern_match,
    remove_redundant_nodes,
    trace_boundary_graph,
)
from kurva_core.topology.planar_graph import build_planar_graph
from kurva_core.topology.regions import (
    ContourElement,
    CurveReference,
    Fragment,
    Node,
    Region,
    build_merged_regions,
    shoelace_area,
)
from kurva_core.topology.subpixel_psf_renderer import (
    classify_shadow_halo,
    compute_pixel_cost,
    compute_pixel_weights_qp,
    extract_42_halo_features,
    run_subpixel_deblending,
)
from kurva_core.topology.watershed import (
    compute_merge_metric,
    quadtree_presegment,
    segment_pixels_potts,
    swap_would_change_topology,
    would_change_topology,
)

__all__ = [
    "BoundaryGraph",
    "ContourElement",
    "CubicBezierSegment",
    "CurveReference",
    "Fragment",
    "Node",
    "Region",
    "STAIRCASE_PATTERNS",
    "build_dcel",
    "build_merged_regions",
    "build_planar_graph",
    "classify_shadow_halo",
    "compute_merge_metric",
    "compute_pixel_cost",
    "compute_pixel_weights_qp",
    "extract_42_halo_features",
    "extract_7node_corner_features",
    "fit_region_beziers",
    "initialize_node_positions",
    "pattern_match",
    "puncture_corners",
    "quadtree_presegment",
    "remove_redundant_nodes",
    "run_subpixel_deblending",
    "segment_pixels_potts",
    "shoelace_area",
    "smooth_contours",
    "smooth_planar_graph",
    "swap_would_change_topology",
    "trace_boundary_graph",
    "would_change_topology",
]
