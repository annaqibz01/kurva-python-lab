"""Pure shared-edge planar graph topology extracted from a pixel label map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as nd_label


@dataclass(frozen=True)
class HalfEdgeRef:
    """Directed reference to a SharedEdge."""

    edge_id: int
    forward: bool


@dataclass
class SharedEdge:
    """Undirected boundary chain shared between two planar faces."""

    edge_id: int
    start_node: tuple[int, int]
    end_node: tuple[int, int]
    left_face: int
    right_face: int
    points: np.ndarray
    is_closed: bool
    primitives: list[object]


@dataclass(frozen=True)
class PlanarFace:
    """Closed planar face with 1 outer ring and N inner hole rings."""

    face_id: int
    label: int
    color_srgb: tuple[int, int, int]
    area_px: int
    outer_ring: tuple[HalfEdgeRef, ...]
    hole_rings: tuple[tuple[HalfEdgeRef, ...], ...]


@dataclass
class PlanarGraph:
    """Complete planar graph with locked junctions, shared edges, and faces."""

    width: int
    height: int
    face_id_map: np.ndarray
    locked_junctions: set[tuple[int, int]]
    edges: list[SharedEdge]
    faces: list[PlanarFace]


def _extract_face_components(
    label_map: np.ndarray, palette_srgb: np.ndarray
) -> tuple[np.ndarray, list[int], list[tuple[int, int, int]], list[int]]:
    h, w = label_map.shape
    face_id_map = np.full((h, w), -1, dtype=np.int32)
    face_labels: list[int] = []
    face_colors: list[tuple[int, int, int]] = []
    face_areas: list[int] = []
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    next_fid = 0
    for lbl in np.unique(label_map):
        lbl_int = int(lbl)
        comp_map, n_comp = nd_label(label_map == lbl_int, structure=struct4)
        c = palette_srgb[lbl_int]
        color_t = (int(c[0]), int(c[1]), int(c[2]))
        for cid in range(1, n_comp + 1):
            mask = comp_map == cid
            face_id_map[mask] = next_fid
            face_labels.append(lbl_int)
            face_colors.append(color_t)
            face_areas.append(int(np.sum(mask)))
            next_fid += 1
    return face_id_map, face_labels, face_colors, face_areas


def _collect_crack_segments(
    face_id_map: np.ndarray,
) -> tuple[dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]], set[tuple[int, int]]]:
    """Collect active crack segments and locked topological junctions."""
    h, w = face_id_map.shape
    padded = np.full((h + 2, w + 2), -1, dtype=np.int32)
    padded[1 : h + 1, 1 : w + 1] = face_id_map
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]] = {}

    def _add_seg(u: tuple[int, int], v: tuple[int, int], lf: int, rf: int) -> None:
        adj.setdefault(u, []).append((v, lf, rf))
        adj.setdefault(v, []).append((u, rf, lf))

    top, bot = padded[0 : h + 1, 1 : w + 1], padded[1 : h + 2, 1 : w + 1]
    for y, x in zip(*np.where(top != bot)):
        _add_seg((int(x), int(y)), (int(x) + 1, int(y)), int(top[y, x]), int(bot[y, x]))

    left, right = padded[1 : h + 1, 0 : w + 1], padded[1 : h + 1, 1 : w + 2]
    for y, x in zip(*np.where(left != right)):
        _add_seg((int(x), int(y)), (int(x), int(y) + 1), int(right[y, x]), int(left[y, x]))

    locked: set[tuple[int, int]] = set()
    for node, nbrs in adj.items():
        if len(nbrs) != 2:
            locked.add(node)
            continue
        x, y = node
        inc = {
            int(padded[y, x]),
            int(padded[y, x + 1]),
            int(padded[y + 1, x]),
            int(padded[y + 1, x + 1]),
        }
        if len(inc) >= 3:
            locked.add(node)
    return adj, locked


def _trace_shared_edges(
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int, int]]],
    locked: set[tuple[int, int]],
) -> list[SharedEdge]:
    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    edges: list[SharedEdge] = []

    def _walk(start: tuple[int, int], nxt: tuple[int, int], lf: int, rf: int) -> None:
        visited.update({(start, nxt), (nxt, start)})
        pts = [start, nxt]
        prev, curr = start, nxt
        while curr not in locked:
            cand = next(
                (nb for nb, _, _ in adj[curr] if nb != prev and (curr, nb) not in visited), None
            )
            if cand is None:
                break
            visited.update({(curr, cand), (cand, curr)})
            pts.append(cand)
            prev, curr = curr, cand
            if curr == start:
                break
        edges.append(
            SharedEdge(
                edge_id=len(edges),
                start_node=start,
                end_node=pts[-1],
                left_face=lf,
                right_face=rf,
                points=np.asarray(pts, dtype=np.float32),
                is_closed=(start == pts[-1]),
                primitives=[],
            )
        )

    for node in sorted(locked):
        for nb, lf, rf in sorted(adj[node], key=lambda item: item[0]):
            if (node, nb) not in visited:
                _walk(node, nb, lf, rf)
    for node in sorted(adj.keys()):
        for nb, lf, rf in sorted(adj[node], key=lambda item: item[0]):
            if (node, nb) not in visited:
                _walk(node, nb, lf, rf)
    return edges


def _ring_signed_area(ring: tuple[HalfEdgeRef, ...], edges: list[SharedEdge]) -> float:
    segs = [
        edges[r.edge_id].points[:-1] if r.forward else edges[r.edge_id].points[:0:-1]
        for r in ring
    ]
    poly = np.vstack(segs)
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _assemble_face_rings(
    face_half_edges: list[HalfEdgeRef], edges: list[SharedEdge]
) -> tuple[tuple[HalfEdgeRef, ...], tuple[tuple[HalfEdgeRef, ...], ...]]:
    outgoing: dict[tuple[int, int], list[HalfEdgeRef]] = {}
    for ref in face_half_edges:
        e = edges[ref.edge_id]
        outgoing.setdefault(e.start_node if ref.forward else e.end_node, []).append(ref)

    used: set[tuple[int, bool]] = set()
    rings: list[tuple[HalfEdgeRef, ...]] = []
    for ref in face_half_edges:
        if (ref.edge_id, ref.forward) in used:
            continue
        ring: list[HalfEdgeRef] = []
        curr = ref
        while (curr.edge_id, curr.forward) not in used:
            used.add((curr.edge_id, curr.forward))
            ring.append(curr)
            e = edges[curr.edge_id]
            end_node = e.end_node if curr.forward else e.start_node
            cands = [r for r in outgoing.get(end_node, []) if (r.edge_id, r.forward) not in used]
            if not cands:
                break
            if len(cands) == 1:
                curr = cands[0]
            else:
                pts_cur = e.points if curr.forward else e.points[::-1]
                in_dir = pts_cur[-1] - pts_cur[-2]
                in_ang = float(np.arctan2(in_dir[1], in_dir[0]))

                def _turn_key(r: HalfEdgeRef) -> float:
                    p = edges[r.edge_id].points if r.forward else edges[r.edge_id].points[::-1]
                    od = p[1] - p[0]
                    return (float(np.arctan2(od[1], od[0])) - in_ang + np.pi) % (2.0 * np.pi)

                curr = min(cands, key=_turn_key)
        if ring:
            rings.append(tuple(ring))

    outer_idx = int(np.argmax([abs(_ring_signed_area(r, edges)) for r in rings]))
    return rings[outer_idx], tuple(r for idx, r in enumerate(rings) if idx != outer_idx)


def build_planar_graph(label_map: np.ndarray, palette_srgb: np.ndarray) -> PlanarGraph:
    """Construct a watertight shared-edge planar graph from a label map."""
    h, w = label_map.shape
    face_id_map, face_labels, face_colors, face_areas = _extract_face_components(
        label_map, palette_srgb
    )
    adj, locked = _collect_crack_segments(face_id_map)
    edges = _trace_shared_edges(adj, locked)
    per_face: dict[int, list[HalfEdgeRef]] = {fid: [] for fid in range(len(face_labels))}
    for e in edges:
        if e.right_face >= 0:
            per_face[e.right_face].append(HalfEdgeRef(e.edge_id, True))
        if e.left_face >= 0:
            per_face[e.left_face].append(HalfEdgeRef(e.edge_id, False))

    faces = [
        PlanarFace(
            fid,
            face_labels[fid],
            face_colors[fid],
            face_areas[fid],
            *_assemble_face_rings(per_face[fid], edges),
        )
        for fid in range(len(face_labels))
    ]
    return PlanarGraph(w, h, face_id_map, locked, edges, faces)
