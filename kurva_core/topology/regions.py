"""Step 2B: Oklab region merging, boundary chain extraction, and 1/256 px grid snapping."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from kurva_core.fields.schema import SUBPIXEL_GRID_SCALE
from kurva_core.topology.predicates import snap_point


@dataclass(frozen=True, slots=True)
class RegionBoundaryChain:
    """A snapped boundary chain separating left_label and right_label (0 = exterior)."""

    left_label: int
    right_label: int
    points: list[tuple[float, float]]
    closed: bool


@dataclass(frozen=True, slots=True)
class MergedRegions:
    """Result of Oklab region merging and pixel-corner boundary extraction."""

    labels: np.ndarray
    region_oklab: dict[int, tuple[float, float, float]]
    chains: list[RegionBoundaryChain]


class _UnionFind:
    """Path-compressed Union-Find over integer region IDs."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def merge_similar_regions(
    labels: np.ndarray,
    oklab: np.ndarray,
    tau_merge: float = 0.04,
) -> tuple[np.ndarray, dict[int, tuple[float, float, float]]]:
    """Merge adjacent regions whose mean Oklab Delta-E is below tau_merge."""
    max_lbl = int(labels.max())
    flat_lbl = labels.ravel()
    counts = np.bincount(flat_lbl, minlength=max_lbl + 1).astype(np.float64)
    sums = np.zeros((max_lbl + 1, 3), dtype=np.float64)
    for ch in range(3):
        sums[:, ch] = np.bincount(flat_lbl, weights=oklab[..., ch].ravel(), minlength=max_lbl + 1)

    means = np.zeros_like(sums)
    valid = counts > 0
    means[valid] = sums[valid] / counts[valid, None]

    # Collect adjacent label pairs vectorized
    h_pairs = np.stack([labels[:, :-1], labels[:, 1:]], axis=-1).reshape(-1, 2)
    v_pairs = np.stack([labels[:-1, :], labels[1:, :]], axis=-1).reshape(-1, 2)
    all_pairs = np.concatenate([h_pairs, v_pairs], axis=0)
    diff_pairs = all_pairs[all_pairs[:, 0] != all_pairs[:, 1]]
    if diff_pairs.size > 0:
        sorted_pairs = np.sort(diff_pairs, axis=1)
        unique_pairs = np.unique(sorted_pairs, axis=0)
    else:
        unique_pairs = np.empty((0, 2), dtype=np.int32)

    uf = _UnionFind(max_lbl + 1)
    for a, b in unique_pairs.tolist():
        de = float(np.linalg.norm(means[a] - means[b]))
        if de < tau_merge:
            uf.union(a, b)

    # Relabel contiguously starting at 1
    remap = np.zeros(max_lbl + 1, dtype=np.int32)
    next_id = 1
    root_to_id: dict[int, int] = {}
    for lbl in range(1, max_lbl + 1):
        if counts[lbl] == 0:
            continue
        root = uf.find(lbl)
        if root not in root_to_id:
            root_to_id[root] = next_id
            next_id += 1
        remap[lbl] = root_to_id[root]

    merged = remap[labels]
    m_counts = np.bincount(merged.ravel(), minlength=next_id).astype(np.float64)
    region_oklab: dict[int, tuple[float, float, float]] = {}
    for ch in range(3):
        ch_sum = np.bincount(merged.ravel(), weights=oklab[..., ch].ravel(), minlength=next_id)
        if ch == 0:
            l_arr = ch_sum / np.maximum(m_counts, 1.0)
        elif ch == 1:
            a_arr = ch_sum / np.maximum(m_counts, 1.0)
        else:
            b_arr = ch_sum / np.maximum(m_counts, 1.0)
    for rid in range(1, next_id):
        region_oklab[rid] = (float(l_arr[rid]), float(a_arr[rid]), float(b_arr[rid]))
    return merged, region_oklab


def extract_snapped_boundary_chains(
    labels: np.ndarray,
    grid_scale: int = SUBPIXEL_GRID_SCALE,
) -> list[RegionBoundaryChain]:
    """Extract maximal boundary chains on the pixel-corner grid snapped to 1/scale."""
    h, w = labels.shape
    padded = np.pad(labels, 1, mode="constant", constant_values=0)
    # Directed crack edges oriented so left_label is on the left of edge (u -> v)
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]] = defaultdict(list)

    # Vertical cracks between padded[y+1, x] (left) and padded[y+1, x+1] (right)
    vy, vx = np.where(padded[1:-1, :-1] != padded[1:-1, 1:])
    for y, x in zip(vy.tolist(), vx.tolist()):
        l_lbl = int(padded[y + 1, x])
        r_lbl = int(padded[y + 1, x + 1])
        # Edge from (x, y) -> (x, y+1) has r_lbl on left, l_lbl on right in image coords
        u, v = (x, y), (x, y + 1)
        adj[u].append((v, l_lbl, r_lbl))
        adj[v].append((u, r_lbl, l_lbl))

    # Horizontal cracks between padded[y, x+1] (top) and padded[y+1, x+1] (bottom)
    hy, hx = np.where(padded[:-1, 1:-1] != padded[1:, 1:-1])
    for y, x in zip(hy.tolist(), hx.tolist()):
        t_lbl = int(padded[y, x + 1])
        b_lbl = int(padded[y + 1, x + 1])
        u, v = (x, y), (x + 1, y)
        adj[u].append((v, b_lbl, t_lbl))
        adj[v].append((u, t_lbl, b_lbl))

    # Keep canonical undirected segments (u < v) and trace maximal chains
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[RegionBoundaryChain] = []
    junction_verts = {pt for pt, nbrs in adj.items() if len(nbrs) != 2}

    def _trace(start: tuple[int, int], nxt: tuple[int, int], l_lbl: int, r_lbl: int) -> None:
        pts_int = [start, nxt]
        visited_edges.add((min(start, nxt), max(start, nxt)))
        curr = nxt
        while curr not in junction_verts and curr != start:
            found = False
            for cand, cl, cr in adj[curr]:
                ekey = (min(curr, cand), max(curr, cand))
                if ekey not in visited_edges and (cl, cr) == (l_lbl, r_lbl):
                    visited_edges.add(ekey)
                    pts_int.append(cand)
                    curr = cand
                    found = True
                    break
            if not found:
                break
        snapped = [snap_point(float(px), float(py), grid_scale) for px, py in pts_int]
        chains.append(
            RegionBoundaryChain(
                left_label=l_lbl,
                right_label=r_lbl,
                points=snapped,
                closed=(snapped[0] == snapped[-1]),
            )
        )

    for u in sorted(junction_verts):
        for v, l_lbl, r_lbl in adj[u]:
            if (min(u, v), max(u, v)) not in visited_edges and l_lbl < r_lbl:
                _trace(u, v, l_lbl, r_lbl)

    for u in sorted(adj):
        for v, l_lbl, r_lbl in adj[u]:
            if (min(u, v), max(u, v)) not in visited_edges and l_lbl < r_lbl:
                _trace(u, v, l_lbl, r_lbl)

    return chains


def build_merged_regions(
    labels: np.ndarray,
    oklab: np.ndarray,
    tau_merge: float = 0.04,
) -> MergedRegions:
    """Merge Oklab-similar regions and extract 1/256-snapped boundary chains."""
    merged, region_oklab = merge_similar_regions(labels, oklab, tau_merge=tau_merge)
    chains = extract_snapped_boundary_chains(merged)
    return MergedRegions(labels=merged, region_oklab=region_oklab, chains=chains)


__all__ = [
    "MergedRegions",
    "RegionBoundaryChain",
    "build_merged_regions",
    "extract_snapped_boundary_chains",
    "merge_similar_regions",
]
