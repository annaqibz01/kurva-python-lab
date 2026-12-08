"""Stage 4 containment DAG with spatial bounding-box pre-filter and pinwheel detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree

from kurva_core.topology.dcel import DCEL


@dataclass(frozen=True, slots=True)
class ContainmentDAG:
    """Face containment hierarchy and rendering order for dual SVG export."""

    ordered_faces: list[int]
    parents: dict[int, int | None]
    children: dict[int, list[int]]
    pinwheel_faces: set[int]


def _bbox(pts: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            x_int = (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0
            if x < x_int:
                inside = not inside
    return inside


def _detect_pinwheel_faces(dcel: DCEL) -> set[int]:
    """Identify faces participating in degree >= 3 junction cycles (pinwheels)."""
    pinwheel: set[int] = set()
    vert_faces: dict[int, set[int]] = {}
    for he in dcel.half_edges.values():
        if he.face > 0 and not he.is_wire:
            vert_faces.setdefault(he.origin, set()).add(he.face)
    for fids in vert_faces.values():
        if len(fids) >= 3:
            pinwheel.update(fids)
    return pinwheel


def build_containment_dag(dcel: DCEL) -> ContainmentDAG:
    """Build face containment DAG using KDTree spatial pre-filtering."""
    fids = [fid for fid, f in dcel.faces.items() if not f.is_exterior and f.outer_he >= 0]
    if not fids:
        return ContainmentDAG(ordered_faces=[], parents={}, children={}, pinwheel_faces=set())

    polys: dict[int, list[tuple[float, float]]] = {}
    bboxes: dict[int, tuple[float, float, float, float]] = {}
    areas: dict[int, float] = {}
    centroids = np.zeros((len(fids), 2), dtype=np.float64)
    max_radius = 1.0

    for idx, fid in enumerate(fids):
        poly = dcel.face_polygon(fid)
        polys[fid] = poly
        bb = _bbox(poly) if poly else (0.0, 0.0, 0.0, 0.0)
        bboxes[fid] = bb
        areas[fid] = dcel.faces[fid].area
        centroids[idx] = [0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])]
        max_radius = max(max_radius, float(np.hypot(bb[2] - bb[0], bb[3] - bb[1])))

    tree = KDTree(centroids)
    parents: dict[int, int | None] = {fid: None for fid in fids}
    children: dict[int, list[int]] = {fid: [] for fid in fids}

    for idx, fid in enumerate(fids):
        poly_c = polys[fid]
        if not poly_c:
            continue
        bb_c = bboxes[fid]
        area_c = areas[fid]
        sample_pt = poly_c[0]
        # Query spatially nearby candidates within max_radius
        cand_indices = tree.query_ball_point(centroids[idx], r=max_radius)
        best_parent: int | None = None
        best_area = float("inf")
        for j in cand_indices:
            pfid = fids[j]
            if pfid == fid or areas[pfid] <= area_c * 1.01:
                continue
            bb_p = bboxes[pfid]
            if bb_c[0] < bb_p[0] - 1.0 or bb_c[2] > bb_p[2] + 1.0:
                continue
            if bb_c[1] < bb_p[1] - 1.0 or bb_c[3] > bb_p[3] + 1.0:
                continue
            if _point_in_polygon(sample_pt, polys[pfid]) and areas[pfid] < best_area:
                best_area = areas[pfid]
                best_parent = pfid
        parents[fid] = best_parent
        if best_parent is not None:
            children[best_parent].append(fid)

    # Sort largest area first (respecting parent -> child DAG order)
    ordered = sorted(fids, key=lambda f: -areas[f])
    pinwheel = _detect_pinwheel_faces(dcel)
    return ContainmentDAG(
        ordered_faces=ordered,
        parents=parents,
        children=children,
        pinwheel_faces=pinwheel,
    )


__all__ = ["ContainmentDAG", "build_containment_dag"]
