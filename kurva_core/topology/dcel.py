"""Stage 4 BoundaryTracer: Lattice node enumeration, contour tracing, and 6-pattern decimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label as cc_label

from kurva_core.topology.regions import (
    NODE_FLAG_DELETED,
    NODE_FLAG_LOCKED,
    NODE_TYPE_BRANCH_OR_PUNCTURED,
    ContourElement,
    Node,
    Region,
    build_merged_regions,
    shoelace_area,
)

IntArray = NDArray[np.int32]

# 6 periodic turn-bit decimation patterns: (input_bits, keep_mask)
STAIRCASE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("00000", "100100"),
    ("010101010", "1001001001"),
    ("010010010", "1001001001"),
    ("1000100010001", "10000100100001"),
    ("0010000100", "10000100001"),
    ("0101001010", "00010000100"),
)


@dataclass
class BoundaryGraph:
    """Planar topological graph with continuous corner Nodes and oriented Regions."""

    width: int
    height: int
    nodes: list[Node]
    regions: list[Region]


def _turn_bit(p_prev: tuple[float, float], p_curr: tuple[float, float], p_next: tuple[float, float]) -> str:
    dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
    dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
    cross = dx1 * dy2 - dy1 * dx2
    return "0" if abs(cross) < 1e-9 else "1"


def pattern_match(turn_bits: str, start: int) -> tuple[int, str] | None:
    """Match turn_bits[start:] against the 6 embedded staircase patterns."""
    n = len(turn_bits)
    for pat_in, keep_mask in STAIRCASE_PATTERNS:
        L = len(pat_in)
        if start + L <= n and turn_bits[start : start + L] == pat_in:
            return L, keep_mask
    return None


def remove_redundant_nodes(graph: BoundaryGraph) -> None:
    """Mark redundant staircase interior nodes deleted (flags |= 0x40) while keeping anchors/branches."""
    for region in graph.regions:
        ces = region.contour_elements
        m = len(ces)
        if m < 6:
            continue
        pts = [(graph.nodes[ce.node_idx].x, graph.nodes[ce.node_idx].y) for ce in ces]
        bits = "".join(_turn_bit(pts[(i - 1) % m], pts[i], pts[(i + 1) % m]) for i in range(m))
        keep = [True] * m
        i = 0
        while i < m:
            nd = graph.nodes[ces[i].node_idx]
            if nd.is_locked or nd.is_branch_or_punctured:
                i += 1
                continue
            matched = pattern_match(bits, i)
            if matched is None:
                i += 1
                continue
            L, mask = matched
            for k_idx, ch in enumerate(mask):
                pos = (i + k_idx) % m
                target_nd = graph.nodes[ces[pos].node_idx]
                if ch == "0" and not target_nd.is_locked and not target_nd.is_branch_or_punctured:
                    keep[pos] = False
            i += L

        kept_ces: list[ContourElement] = []
        for idx, ce in enumerate(ces):
            if keep[idx]:
                kept_ces.append(ce)
            else:
                graph.nodes[ce.node_idx].flags |= NODE_FLAG_DELETED
        if len(kept_ces) >= 3:
            region.contour_elements = kept_ces
            region.contour_node_ids = [ce.node_idx for ce in kept_ces]


def _relabel_connected(label_map: IntArray) -> IntArray:
    """Ensure every 4-connected component has a unique region ID."""
    out = np.zeros_like(label_map, dtype=np.int32)
    next_id = 0
    for uid in np.unique(label_map):
        comp, n_comp = cc_label(label_map == uid)
        for c in range(1, n_comp + 1):
            out[comp == c] = next_id
            next_id += 1
    return out


def trace_boundary_graph(
    label_map: IntArray,
    image_f: NDArray[np.float64],
    decimate: bool = True,
) -> BoundaryGraph:
    """Enumerate lattice boundary nodes, trace closed region contours, and decimate staircases."""
    label_map = _relabel_connected(label_map)
    h, w = label_map.shape
    regions = build_merged_regions(label_map, image_f)
    reg_by_id = {r.region_id: r for r in regions}

    node_map: dict[tuple[int, int], int] = {}
    nodes: list[Node] = []

    def get_node(ix: int, iy: int) -> int:
        key = (ix, iy)
        if key in node_map:
            return node_map[key]
        idx = len(nodes)
        is_border = ix == 0 or ix == w or iy == 0 or iy == h
        flags = NODE_FLAG_LOCKED if is_border else 0
        nodes.append(Node(x=float(ix), y=float(iy), init_x=float(ix), init_y=float(iy), index=idx, flags=flags))
        node_map[key] = idx
        return idx

    # Collect directed boundary edges per region (CCW in pixel-corner coords: y-down -> interior on left)
    dir_edges_by_reg: dict[int, dict[tuple[int, int], list[tuple[tuple[int, int], int]]]] = {
        r.region_id: {} for r in regions
    }
    for y in range(h):
        for x in range(w):
            rid = int(label_map[y, x])
            # Top edge: (x, y) -> (x+1, y) if top neighbor != rid
            if y == 0 or int(label_map[y - 1, x]) != rid:
                adj = -1 if y == 0 else int(label_map[y - 1, x])
                dir_edges_by_reg[rid].setdefault((x, y), []).append(((x + 1, y), adj))
            # Right edge: (x+1, y) -> (x+1, y+1)
            if x == w - 1 or int(label_map[y, x + 1]) != rid:
                adj = -1 if x == w - 1 else int(label_map[y, x + 1])
                dir_edges_by_reg[rid].setdefault((x + 1, y), []).append(((x + 1, y + 1), adj))
            # Bottom edge: (x+1, y+1) -> (x, y+1)
            if y == h - 1 or int(label_map[y + 1, x]) != rid:
                adj = -1 if y == h - 1 else int(label_map[y + 1, x])
                dir_edges_by_reg[rid].setdefault((x + 1, y + 1), []).append(((x, y + 1), adj))
            # Left edge: (x, y+1) -> (x, y)
            if x == 0 or int(label_map[y, x - 1]) != rid:
                adj = -1 if x == 0 else int(label_map[y, x - 1])
                dir_edges_by_reg[rid].setdefault((x, y + 1), []).append(((x, y), adj))

    vertex_regions: dict[int, set[int]] = {}
    for rid, edge_dict in dir_edges_by_reg.items():
        reg = reg_by_id[rid]
        if not edge_dict:
            continue
        start = min(edge_dict.keys())
        curr = start
        loop_ces: list[ContourElement] = []
        visited_steps = 0
        max_steps = sum(len(v) for v in edge_dict.values()) + 2
        while visited_steps < max_steps:
            cands = edge_dict.get(curr)
            if not cands:
                break
            nxt, adj = cands.pop(0)
            n_idx = get_node(curr[0], curr[1])
            loop_ces.append(ContourElement(node_idx=n_idx, adjacent_region_idx=adj, flags=0))
            vertex_regions.setdefault(n_idx, set()).add(rid)
            if adj >= 0:
                reg_by_id[rid].iric_neighbors.append(adj)
            curr = nxt
            visited_steps += 1
            if curr == start:
                break
        reg.contour_elements = loop_ces
        reg.contour_node_ids = [ce.node_idx for ce in loop_ces]
        reg.iric_neighbors = sorted(set(reg.iric_neighbors))
        pts = [(nodes[ce.node_idx].x, nodes[ce.node_idx].y) for ce in loop_ces]
        reg.area = abs(shoelace_area(pts))

    for n_idx, rids in vertex_regions.items():
        if len(rids) >= 3:
            nodes[n_idx].node_type = NODE_TYPE_BRANCH_OR_PUNCTURED

    graph = BoundaryGraph(width=w, height=h, nodes=nodes, regions=regions)
    if decimate:
        remove_redundant_nodes(graph)
    return graph


def build_dcel(label_map: IntArray, image_f: NDArray[np.float64] | None = None) -> BoundaryGraph:
    """Compatibility wrapper for Stage 4 DCEL / BoundaryGraph construction."""
    img = np.ones((*label_map.shape, 4), dtype=np.float64) if image_f is None else image_f
    return trace_boundary_graph(label_map, img, decimate=True)
