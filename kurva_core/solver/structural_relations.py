"""Sub-Solver 3C: O(N log N) structural geometric relation and symmetry detector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree

from kurva_core.solver.primitives import (
    CirclePrimitive,
    CircularArc,
    EllipsePrimitive,
    EllipticalArc,
    LineSegment,
    Primitive,
)


@dataclass(frozen=True, slots=True)
class PrimitiveRef:
    """Reference to a primitive within a face's primitive list."""

    face_id: int
    prim_idx: int


@dataclass(frozen=True, slots=True)
class StructuralRelation:
    """Detected geometric relation between one or two primitives."""

    kind: str  # horizontal, vertical, parallel, orthogonal, collinear, concentric, mirror
    group_id: int
    a: PrimitiveRef
    b: PrimitiveRef | None = None
    target_value: float = 0.0
    axis: tuple[float, float, float] | None = None  # (nx, ny, d) for mirror line nx*x + ny*y = d


@dataclass(frozen=True, slots=True)
class SymmetryAxis:
    """Detected global mirror symmetry axis."""

    kind: str
    origin: tuple[float, float]
    direction: tuple[float, float]
    score: float


@dataclass(frozen=True, slots=True)
class RelationReport:
    """All detected structural relations and global symmetries."""

    relations: list[StructuralRelation]
    symmetries: list[SymmetryAxis]


def _line_angle_mod_pi(seg: LineSegment) -> float:
    ang = math.atan2(seg.p1[1] - seg.p0[1], seg.p1[0] - seg.p0[0])
    while ang < 0.0:
        ang += math.pi
    while ang >= math.pi:
        ang -= math.pi
    return ang


def _angle_diff_pi(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _prim_center_radius(prim: Primitive) -> tuple[tuple[float, float], float] | None:
    if isinstance(prim, (CircularArc, CirclePrimitive)):
        return prim.center, prim.radius
    if isinstance(prim, (EllipticalArc, EllipsePrimitive)):
        return prim.center, 0.5 * (prim.rx + prim.ry)
    return None


def _prim_midpoint(prim: Primitive) -> tuple[float, float] | None:
    if isinstance(prim, LineSegment):
        return (0.5 * (prim.p0[0] + prim.p1[0]), 0.5 * (prim.p0[1] + prim.p1[1]))
    cr = _prim_center_radius(prim)
    if cr is not None:
        return cr[0]
    if hasattr(prim, "p0") and hasattr(prim, "p3"):
        return (0.5 * (prim.p0[0] + prim.p3[0]), 0.5 * (prim.p0[1] + prim.p3[1]))
    return None


def detect_structural_relations(
    face_primitives: dict[int, list[Primitive]],
    angle_thresh_deg: float = 2.5,
    radius_rel_thresh: float = 0.03,
    collinear_dist_px: float = 1.5,
    concentric_dist_px: float = 2.0,
    max_neighbors: int = 16,
) -> RelationReport:
    """Detect parallel, orthogonal, collinear, concentric, equal-radius, and mirror relations."""
    angle_rad = math.radians(angle_thresh_deg)
    n_bins = max(1, int(round(180.0 / angle_thresh_deg)))
    bin_width = math.pi / n_bins
    ortho_offset = n_bins // 2

    lines: list[tuple[PrimitiveRef, LineSegment, float, tuple[float, float]]] = []
    arcs: list[tuple[PrimitiveRef, tuple[float, float], float]] = []
    all_mids: list[tuple[PrimitiveRef, tuple[float, float]]] = []

    for fid, prims in face_primitives.items():
        for idx, prim in enumerate(prims):
            ref = PrimitiveRef(face_id=fid, prim_idx=idx)
            mid = _prim_midpoint(prim)
            if mid is not None:
                all_mids.append((ref, mid))
            if isinstance(prim, LineSegment):
                length = math.hypot(prim.p1[0] - prim.p0[0], prim.p1[1] - prim.p0[1])
                if length >= 1.5:
                    ang = _line_angle_mod_pi(prim)
                    lines.append((ref, prim, ang, (mid[0], mid[1])))
            else:
                cr = _prim_center_radius(prim)
                if cr is not None and cr[1] >= 1.0:
                    arcs.append((ref, cr[0], cr[1]))

    relations: list[StructuralRelation] = []
    gid = 0

    # 1. Axis alignment (horizontal / vertical)
    for ref, _seg, ang, _mid in lines:
        if min(ang, math.pi - ang) < angle_rad:
            relations.append(StructuralRelation(kind="horizontal", group_id=gid, a=ref))
            gid += 1
        elif abs(ang - 0.5 * math.pi) < angle_rad:
            relations.append(StructuralRelation(kind="vertical", group_id=gid, a=ref))
            gid += 1

    # 2. Angle-bucketed + KDTree O(N log N) parallel, orthogonal, and collinear detection
    if len(lines) >= 2:
        line_pts = np.array([item[3] for item in lines], dtype=np.float64)
        line_tree = KDTree(line_pts)
        seen_pairs: set[tuple[int, int, str]] = set()
        k_query = min(max_neighbors, len(lines))
        _, nn_indices = line_tree.query(line_pts, k=k_query)
        if k_query == 1:
            nn_indices = nn_indices[:, None]

        for i, (ref_i, _seg_i, ang_i, mid_i) in enumerate(lines):
            b_i = int(ang_i / bin_width) % n_bins
            para_bins = {(b_i - 1) % n_bins, b_i, (b_i + 1) % n_bins}
            orth_bins = {(b_i + ortho_offset + d) % n_bins for d in (-1, 0, 1)}
            for j in nn_indices[i]:
                j_int = int(j)
                if j_int <= i:
                    continue
                ref_j, _seg_j, ang_j, mid_j = lines[j_int]
                b_j = int(ang_j / bin_width) % n_bins
                if b_j in para_bins and _angle_diff_pi(ang_i, ang_j) < angle_rad:
                    if (i, j_int, "parallel") not in seen_pairs:
                        seen_pairs.add((i, j_int, "parallel"))
                        nx, ny = -math.sin(ang_i), math.cos(ang_i)
                        perp_off = abs((mid_j[0] - mid_i[0]) * nx + (mid_j[1] - mid_i[1]) * ny)
                        kind = "collinear" if perp_off < collinear_dist_px else "parallel"
                        relations.append(StructuralRelation(kind, gid, ref_i, ref_j))
                        gid += 1
                elif (
                    b_j in orth_bins
                    and abs(_angle_diff_pi(ang_i, ang_j) - 0.5 * math.pi) < angle_rad
                ):
                    if (i, j_int, "orthogonal") not in seen_pairs:
                        seen_pairs.add((i, j_int, "orthogonal"))
                        relations.append(StructuralRelation("orthogonal", gid, ref_i, ref_j))
                        gid += 1

    # 3. Arc concentricity & equal radii via KDTree (K <= 16)
    if len(arcs) >= 2:
        centers = np.array([a[1] for a in arcs], dtype=np.float64)
        arc_tree = KDTree(centers)
        k_arc = min(max_neighbors, len(arcs))
        dists, arc_nn = arc_tree.query(centers, k=k_arc)
        if k_arc == 1:
            arc_nn = arc_nn[:, None]
            dists = dists[:, None]
        for i, (ref_i, _ci, ri) in enumerate(arcs):
            for col in range(k_arc):
                j_int = int(arc_nn[i, col])
                if j_int <= i:
                    continue
                ref_j, _cj, rj = arcs[j_int]
                if float(dists[i, col]) < concentric_dist_px:
                    relations.append(StructuralRelation("concentric", gid, ref_i, ref_j))
                    gid += 1
                if abs(ri - rj) / max(ri, rj, 1e-6) < radius_rel_thresh:
                    relations.append(StructuralRelation("equal_radius", gid, ref_i, ref_j))
                    gid += 1

    # 4. Global mirror symmetry detection via KDTree O(N log N)
    symmetries: list[SymmetryAxis] = []
    if len(all_mids) >= 4:
        pts = np.array([m[1] for m in all_mids], dtype=np.float64)
        centroid = np.mean(pts, axis=0)
        mid_tree = KDTree(pts)
        for kind, nx, ny in [("mirror_x", 1.0, 0.0), ("mirror_y", 0.0, 1.0)]:
            d_axis = nx * float(centroid[0]) + ny * float(centroid[1])
            proj = pts[:, 0] * nx + pts[:, 1] * ny - d_axis
            reflected = pts - 2.0 * proj[:, None] * np.array([[nx, ny]], dtype=np.float64)
            dists_m, nn_m = mid_tree.query(reflected, k=1)
            matches = [idx for idx, dm in enumerate(dists_m) if dm < 2.5]
            score = float(len(matches)) / float(len(all_mids))
            if score >= 0.6:
                symmetries.append(
                    SymmetryAxis(
                        kind=kind,
                        origin=(float(centroid[0]), float(centroid[1])),
                        direction=(-ny, nx),
                        score=score,
                    )
                )
                for i in matches:
                    j = int(nn_m[i])
                    if i < j:
                        relations.append(
                            StructuralRelation(
                                kind="mirror",
                                group_id=gid,
                                a=all_mids[i][0],
                                b=all_mids[j][0],
                                axis=(nx, ny, d_axis),
                            )
                        )
                gid += 1

    return RelationReport(relations=relations, symmetries=symmetries)


__all__ = [
    "PrimitiveRef",
    "RelationReport",
    "StructuralRelation",
    "SymmetryAxis",
    "detect_structural_relations",
]
