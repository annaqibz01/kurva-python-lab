"""Stage 4: Cross-Face Albedo Merge dissolving shared edges of unified objects."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kurva_core.serialize.containment import ContainmentDAG
from kurva_core.serialize.gradients import FaceFill, GradientDef
from kurva_core.solver.primitives import LineSegment, Primitive
from kurva_core.topology.dcel import DCEL


@dataclass(frozen=True, slots=True)
class MergedRenderItem:
    """Unified base shape plus overlying translucent gradient layers for SVG export."""

    face_ids: list[int]
    base_color: tuple[float, float, float]
    base_gradient: GradientDef | None
    base_primitives: list[Primitive]
    overlays: list[tuple[list[Primitive], GradientDef]]
    is_underlying: bool
    is_pinwheel: bool


def _oklab_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _trace_group_boundary(dcel: DCEL, group: set[int]) -> list[Primitive]:
    """Trace outer boundary of a union of DCEL faces by dissolving shared interior edges."""
    boundary_hes = [
        he
        for he in dcel.half_edges.values()
        if not he.is_wire
        and he.face in group
        and he.twin >= 0
        and dcel.half_edges[he.twin].face not in group
    ]
    if not boundary_hes:
        return []

    by_origin: dict[int, list[int]] = {}
    for he in boundary_hes:
        by_origin.setdefault(he.origin, []).append(he.hid)

    used: set[int] = set()
    prims: list[Primitive] = []
    for start_he in boundary_hes:
        if start_he.hid in used:
            continue
        curr_hid = start_he.hid
        chain_pts: list[tuple[float, float]] = []
        steps = 0
        while curr_hid not in used and steps <= len(boundary_hes):
            used.add(curr_hid)
            he = dcel.half_edges[curr_hid]
            pts = he.points
            if pts:
                if not chain_pts:
                    chain_pts.extend(pts)
                else:
                    chain_pts.extend(pts[1:])
            twin_he = dcel.half_edges[he.twin]
            next_v = twin_he.origin
            cands = [h for h in by_origin.get(next_v, []) if h not in used]
            if not cands:
                break
            curr_hid = cands[0]
            steps += 1
        if len(chain_pts) >= 3:
            if chain_pts[0] == chain_pts[-1]:
                chain_pts = chain_pts[:-1]
            for i in range(len(chain_pts)):
                prims.append(LineSegment(p0=chain_pts[i], p1=chain_pts[(i + 1) % len(chain_pts)]))
        if prims:
            break
    return prims


def merge_cross_face_albedos(
    dcel: DCEL,
    dag: ContainmentDAG,
    face_primitives: dict[int, list[Primitive]],
    face_fills: dict[int, FaceFill],
    tau_albedo: float = 0.035,
) -> list[MergedRenderItem]:
    """Merge adjacent DCEL faces with matching base albedo after translucent peeling."""
    fids = list(dag.ordered_faces)
    if not fids:
        return []

    parent: dict[int, int] = {fid: fid for fid in fids}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    order_idx = {fid: i for i, fid in enumerate(fids)}
    for he in dcel.half_edges.values():
        if he.is_wire or he.twin < 0:
            continue
        fa = he.face
        fb = dcel.half_edges[he.twin].face
        if fa <= 0 or fb <= 0 or fa >= fb or fa not in parent or fb not in parent:
            continue
        fill_a = face_fills.get(fa)
        fill_b = face_fills.get(fb)
        if fill_a is None or fill_b is None:
            continue
        if fill_a.base_gradient is not None or fill_b.base_gradient is not None:
            continue
        if _oklab_dist(fill_a.base_color, fill_b.base_color) < tau_albedo:
            _union(fa, fb)

    groups: dict[int, list[int]] = {}
    for fid in fids:
        groups.setdefault(_find(fid), []).append(fid)

    # Sort groups by earliest DAG order so containment painting order is preserved
    sorted_groups = sorted(groups.values(), key=lambda g: min(order_idx[fid] for fid in g))
    items: list[MergedRenderItem] = []

    for g_idx, g_fids in enumerate(sorted_groups):
        overlays: list[tuple[list[Primitive], GradientDef]] = []
        for fid in g_fids:
            fill = face_fills.get(fid)
            if fill is not None and fill.overlays:
                f_prims = face_primitives.get(fid, [])
                if f_prims:
                    for ov in fill.overlays:
                        overlays.append((f_prims, ov))

        if len(g_fids) == 1:
            fid = g_fids[0]
            fill = face_fills.get(fid) or FaceFill(base_color=dcel.faces[fid].oklab_color)
            prims = face_primitives.get(fid, [])
            is_under = bool(dag.children.get(fid)) or (fid in dag.pinwheel_faces) or (
                g_idx < len(sorted_groups) - 1
            )
            items.append(
                MergedRenderItem(
                    face_ids=[fid],
                    base_color=fill.base_color,
                    base_gradient=fill.base_gradient,
                    base_primitives=prims,
                    overlays=overlays,
                    is_underlying=is_under,
                    is_pinwheel=fid in dag.pinwheel_faces,
                )
            )
        else:
            merged_prims = _trace_group_boundary(dcel, set(g_fids))
            if not merged_prims:
                merged_prims = face_primitives.get(g_fids[0], [])
            # Average base albedo across merged faces
            cols = [face_fills[fid].base_color for fid in g_fids if fid in face_fills]
            avg_col = (
                sum(c[0] for c in cols) / len(cols),
                sum(c[1] for c in cols) / len(cols),
                sum(c[2] for c in cols) / len(cols),
            )
            is_under = any(bool(dag.children.get(fid)) for fid in g_fids) or (
                g_idx < len(sorted_groups) - 1
            )
            items.append(
                MergedRenderItem(
                    face_ids=g_fids,
                    base_color=avg_col,
                    base_gradient=None,
                    base_primitives=merged_prims,
                    overlays=overlays,
                    is_underlying=is_under,
                    is_pinwheel=any(fid in dag.pinwheel_faces for fid in g_fids),
                )
            )

    return items


__all__ = ["MergedRenderItem", "merge_cross_face_albedos"]
