"""Step 2C: Canonical planar Doubly-Connected Edge List (DCEL) with SHA-256 hash."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from kurva_core.topology.predicates import orient2d, polygon_signed_area, snap_point
from kurva_core.topology.regions import MergedRegions


@dataclass(slots=True)
class Vertex:
    """Planar vertex snapped to 1/256 px grid; degree >= 3 or C0 corners are locked."""

    vid: int
    x: float
    y: float
    locked: bool = False
    kind: str = "regular"


@dataclass(slots=True)
class HalfEdge:
    """Directed half-edge with twin pairing, boundary chain, and face reference."""

    hid: int
    origin: int
    twin: int = -1
    next_he: int = -1
    prev_he: int = -1
    face: int = 0
    points: list[tuple[float, float]] = field(default_factory=list)
    is_wire: bool = False


@dataclass(slots=True)
class Face:
    """Planar face bounded by an outer half-edge cycle and optional hole cycles."""

    fid: int
    outer_he: int = -1
    oklab_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    area: float = 0.0
    is_exterior: bool = False


class DCEL:
    """Canonical planar Doubly-Connected Edge List DCEL = (V, H, F)."""

    def __init__(self) -> None:
        self.vertices: dict[int, Vertex] = {}
        self.half_edges: dict[int, HalfEdge] = {}
        self.faces: dict[int, Face] = {}
        self._coord_to_vid: dict[tuple[float, float], int] = {}

    def get_or_create_vertex(
        self, x: float, y: float, locked: bool = False, kind: str = "regular"
    ) -> Vertex:
        sx, sy = snap_point(x, y)
        key = (sx, sy)
        if key in self._coord_to_vid:
            v = self.vertices[self._coord_to_vid[key]]
            if locked:
                v.locked = True
                v.kind = kind
            return v
        vid = len(self.vertices)
        v = Vertex(vid=vid, x=sx, y=sy, locked=locked, kind=kind)
        self.vertices[vid] = v
        self._coord_to_vid[key] = vid
        return v

    def add_edge_pair(
        self,
        points: list[tuple[float, float]],
        face_left: int,
        face_right: int,
        is_wire: bool = False,
    ) -> tuple[HalfEdge, HalfEdge]:
        snapped = [snap_point(px, py) for px, py in points]
        v_start = self.get_or_create_vertex(*snapped[0])
        v_end = self.get_or_create_vertex(*snapped[-1])
        h_fwd_id = len(self.half_edges)
        h_rev_id = h_fwd_id + 1
        h_fwd = HalfEdge(
            h_fwd_id, v_start.vid, h_rev_id, face=face_left, points=snapped, is_wire=is_wire
        )
        h_rev = HalfEdge(
            h_rev_id, v_end.vid, h_fwd_id, face=face_right,
            points=list(reversed(snapped)), is_wire=is_wire,
        )
        self.half_edges[h_fwd_id] = h_fwd
        self.half_edges[h_rev_id] = h_rev
        return h_fwd, h_rev

    def lock_high_degree_and_junctions(
        self, junction_nodes: list[tuple[float, float, str]], radius: float = 1.5
    ) -> None:
        """Lock all vertices of degree >= 3 and those near verified C0/junction nodes."""
        deg: dict[int, int] = {vid: 0 for vid in self.vertices}
        for he in self.half_edges.values():
            deg[he.origin] = deg.get(he.origin, 0) + 1
        # Each undirected edge contributes 2 half-edges per incident vertex pair
        for vid, count in deg.items():
            if count >= 3:
                self.vertices[vid].locked = True
                self.vertices[vid].kind = "junc_deg3"

        r2 = radius * radius
        for jx, jy, jkind in junction_nodes:
            best_v: Vertex | None = None
            best_d2 = r2
            for v in self.vertices.values():
                d2 = (v.x - jx) ** 2 + (v.y - jy) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_v = v
            if best_v is not None:
                best_v.locked = True
                best_v.kind = jkind

    def validate_face_ccw(self, fid: int) -> bool:
        """Validate non-degenerate CCW orientation using Shewchuk orient2d."""
        face = self.faces[fid]
        if face.is_exterior or face.outer_he < 0:
            return True
        pts = self.face_polygon(fid)
        if len(pts) < 3:
            return False
        area = polygon_signed_area(pts)
        if abs(area) < 1e-9:
            return False
        # Verify local convexity at bottom-most, left-most vertex via exact orient2d
        idx = min(range(len(pts)), key=lambda i: (pts[i][1], pts[i][0]))
        a = pts[(idx - 1) % len(pts)]
        b = pts[idx]
        c = pts[(idx + 1) % len(pts)]
        return orient2d(a[0], a[1], b[0], b[1], c[0], c[1]) >= 0.0 and area > 0.0

    def face_polygon(self, fid: int) -> list[tuple[float, float]]:
        """Reconstruct ordered boundary points for face `fid`."""
        face = self.faces[fid]
        if face.outer_he < 0:
            return []
        pts: list[tuple[float, float]] = []
        start = face.outer_he
        curr = start
        visited: set[int] = set()
        while curr >= 0 and curr not in visited:
            visited.add(curr)
            he = self.half_edges[curr]
            pts.extend(he.points[:-1])
            curr = he.next_he
            if curr == start:
                break
        return pts

    def topology_hash(self) -> str:
        """Compute deterministic SHA-256 hash (`s2_dcel_topology`) of the DCEL graph."""
        h = hashlib.sha256()
        for vid in sorted(self.vertices):
            v = self.vertices[vid]
            h.update(f"V:{vid}:{v.x:.6f}:{v.y:.6f}:{int(v.locked)};".encode())
        for hid in sorted(self.half_edges):
            he = self.half_edges[hid]
            h.update(
                f"H:{hid}:{he.origin}:{he.twin}:{he.face}:{int(he.is_wire)}:{len(he.points)};".encode()
            )
        for fid in sorted(self.faces):
            f = self.faces[fid]
            h.update(f"F:{fid}:{f.outer_he}:{int(f.is_exterior)};".encode())
        return h.hexdigest()


def _link_face_cycles(dcel: DCEL) -> None:
    """Link half-edges into closed cycles per face and compute signed areas."""
    face_hes: dict[int, list[HalfEdge]] = {}
    for he in dcel.half_edges.values():
        if he.face > 0 and not he.is_wire:
            face_hes.setdefault(he.face, []).append(he)

    for fid, hes in face_hes.items():
        by_origin: dict[int, list[HalfEdge]] = {}
        for he in hes:
            by_origin.setdefault(he.origin, []).append(he)
        used: set[int] = set()
        best_loop: list[HalfEdge] = []
        best_area = -1.0
        for start_he in hes:
            if start_he.hid in used:
                continue
            loop: list[HalfEdge] = []
            curr = start_he
            while curr.hid not in used:
                used.add(curr.hid)
                loop.append(curr)
                end_pt = curr.points[-1]
                end_vid = dcel.get_or_create_vertex(*end_pt).vid
                cands = [c for c in by_origin.get(end_vid, []) if c.hid not in used]
                if not cands:
                    break
                curr = cands[0]
            if not loop:
                continue
            pts = [p for h_item in loop for p in h_item.points[:-1]]
            area = polygon_signed_area(pts)
            # Ensure CCW orientation in (x, y) by reversing half-edge cycle links if needed
            if area < 0.0:
                loop = list(reversed(loop))
                for h_item in loop:
                    h_item.points = list(reversed(h_item.points))
                    h_item.origin = dcel.get_or_create_vertex(*h_item.points[0]).vid
                area = -area
            if area > best_area:
                best_area = area
                best_loop = loop
        if best_loop:
            for idx, he in enumerate(best_loop):
                nxt = best_loop[(idx + 1) % len(best_loop)]
                he.next_he = nxt.hid
                nxt.prev_he = he.hid
            dcel.faces[fid].outer_he = best_loop[0].hid
            dcel.faces[fid].area = best_area


def build_dcel(
    merged: MergedRegions,
    junction_nodes: list[tuple[float, float, str]] | None = None,
    wire_polylines: list[list[tuple[float, float]]] | None = None,
) -> DCEL:
    """Build a watertight planar DCEL from merged regions, junctions, and wire strokes."""
    dcel = DCEL()
    dcel.faces[0] = Face(fid=0, outer_he=-1, is_exterior=True)
    for fid, oklab_col in merged.region_oklab.items():
        dcel.faces[fid] = Face(fid=fid, oklab_color=oklab_col, is_exterior=False)

    for chain in merged.chains:
        if len(chain.points) >= 2:
            dcel.add_edge_pair(chain.points, chain.left_label, chain.right_label, is_wire=False)

    _link_face_cycles(dcel)
    for poly in wire_polylines or ():
        if len(poly) >= 2:
            dcel.add_edge_pair(poly, face_left=0, face_right=0, is_wire=True)
    dcel.lock_high_degree_and_junctions(junction_nodes or [])
    return dcel


__all__ = ["DCEL", "Face", "HalfEdge", "Vertex", "build_dcel"]
