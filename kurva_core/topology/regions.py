"""Core topological data structures: Node, ContourElement, CurveReference, Region, Fragment."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

NODE_TYPE_REGULAR = 0
NODE_TYPE_BRANCH_OR_PUNCTURED = 3
NODE_FLAG_DELETED = 0x40
NODE_FLAG_LOCKED = 0x80
CE_FLAG_PUNCTURED = 0x01


@dataclass
class Node:
    """Planar graph vertex in continuous pixel-corner space [0, W] x [0, H]."""

    x: float
    y: float
    init_x: float
    init_y: float
    index: int
    node_type: int = NODE_TYPE_REGULAR
    flags: int = 0
    state: int = 0
    links: list[tuple[int, int]] = field(default_factory=list)

    @property
    def is_deleted(self) -> bool:
        return (self.flags & NODE_FLAG_DELETED) != 0

    @property
    def is_locked(self) -> bool:
        return (self.flags & NODE_FLAG_LOCKED) != 0

    @property
    def is_branch_or_punctured(self) -> bool:
        return self.node_type == NODE_TYPE_BRANCH_OR_PUNCTURED


@dataclass
class ContourElement:
    """Directed vertex step on a Region boundary with adjacent region index."""

    node_idx: int
    adjacent_region_idx: int
    flags: int = 0

    @property
    def is_punctured(self) -> bool:
        return (self.flags & CE_FLAG_PUNCTURED) != 0


@dataclass
class CurveReference:
    """Reference from a Region boundary to a fitted Bezier curve chain."""

    curve_idx: int
    curve_type: int
    neighbor_region_id: int
    owner: int
    ce_a: int
    ce_b: int


@dataclass
class Region:
    """Connected vector region with palette color, contour loop, and hierarchy."""

    region_id: int
    palette_index: int
    rgba_u8: tuple[int, int, int, int]
    rgba_f: tuple[float, float, float, float]
    contour_node_ids: list[int] = field(default_factory=list)
    contour_elements: list[ContourElement] = field(default_factory=list)
    iric_neighbors: list[int] = field(default_factory=list)
    parent_region_id: int = -1
    child_regions: list[int] = field(default_factory=list)
    curve_refs: list[CurveReference] = field(default_factory=list)
    area: float = 0.0
    pixel_count: int = 0
    interior_count: int = 0
    is_shadow_halo: bool = False


@dataclass
class Fragment:
    """Contour sub-chain between branch/punctured corners for Bezier fitting."""

    start_offset: int
    length: int
    next_idx: int = -1
    cached_self_cost: float = 0.0
    dirty_flag: int = 1


def shoelace_area(points: list[tuple[float, float]]) -> float:
    """Compute signed Shoelace area of a closed 2D polygon."""
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def build_merged_regions(label_map: NDArray[np.int32], image_f: NDArray[np.float64]) -> list[Region]:
    """Build Region objects from an integer label map and float RGBA image."""
    h, w = label_map.shape
    unique_ids = np.unique(label_map)
    regions: list[Region] = []
    for rid in unique_ids:
        mask = label_map == rid
        count = int(np.sum(mask))
        mean_rgba = np.mean(image_f[mask], axis=0)
        if mean_rgba.shape[0] == 3:
            rgba_f = (float(mean_rgba[0]), float(mean_rgba[1]), float(mean_rgba[2]), 1.0)
        else:
            rgba_f = (float(mean_rgba[0]), float(mean_rgba[1]), float(mean_rgba[2]), float(mean_rgba[3]))
        rgba_u8 = tuple(int(np.clip(round(c * 255.0), 0, 255)) for c in rgba_f)
        assert len(rgba_u8) == 4
        # Count interior pixels (all 4-neighbors share label)
        interior = 0
        if h > 2 and w > 2:
            interior_mask = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
            interior = int(np.sum(interior_mask))
        regions.append(
            Region(
                region_id=int(rid),
                palette_index=int(rid),
                rgba_u8=(rgba_u8[0], rgba_u8[1], rgba_u8[2], rgba_u8[3]),
                rgba_f=rgba_f,
                pixel_count=count,
                interior_count=interior,
            )
        )
    return regions
