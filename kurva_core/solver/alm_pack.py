"""Sub-Solver 3C: Primitive parameter packing, unpacking, and Xing penalty."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.solver.primitives import (
    CirclePrimitive,
    CircularArc,
    CubicBezier,
    LineSegment,
    Primitive,
)


def _orient2d(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def cubic_xing_penalty(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> float:
    """Differentiable Xing penalty preventing cubic Bezier control-polygon self-intersection."""
    chord2 = max((p3[0] - p0[0]) ** 2 + (p3[1] - p0[1]) ** 2, 1.0)
    scale = chord2 * 0.25
    a1 = _orient2d(p0, p1, p2)
    a2 = _orient2d(p0, p1, p3)
    b1 = _orient2d(p2, p3, p0)
    b2 = _orient2d(p2, p3, p1)
    xing = _softplus(-a1 * a2 / (scale * scale)) * _softplus(-b1 * b2 / (scale * scale))
    dot1 = (p1[0] - p0[0]) * (p3[0] - p0[0]) + (p1[1] - p0[1]) * (p3[1] - p0[1])
    dot2 = (p2[0] - p3[0]) * (p0[0] - p3[0]) + (p2[1] - p3[1]) * (p0[1] - p3[1])
    return float(xing + 0.25 * (_softplus(-dot1 / scale) + _softplus(-dot2 / scale)))


def pack_primitives(
    face_primitives: dict[int, list[Primitive]],
    locked_coords: set[tuple[float, float]],
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[str, list[int]]], list[bool]]:
    """Pack editable primitive coordinates into vector theta0 and index map."""
    coords: list[float] = []
    locked_mask: list[bool] = []
    pt_cache: dict[tuple[int, float, float], int] = {}
    prim_map: dict[tuple[int, int], tuple[str, list[int]]] = {}

    def _add_pt(fid: int, pt: tuple[float, float], share: bool) -> int:
        key = (fid, round(pt[0], 4), round(pt[1], 4))
        if share and key in pt_cache:
            return pt_cache[key]
        idx = len(coords)
        coords.extend([float(pt[0]), float(pt[1])])
        is_lock = any(
            abs(pt[0] - lx) < 0.15 and abs(pt[1] - ly) < 0.15 for lx, ly in locked_coords
        )
        locked_mask.extend([is_lock, is_lock])
        if share:
            pt_cache[key] = idx
        return idx

    for fid, prims in face_primitives.items():
        for p_idx, prim in enumerate(prims):
            if isinstance(prim, LineSegment):
                i0, i1 = _add_pt(fid, prim.p0, True), _add_pt(fid, prim.p1, True)
                prim_map[(fid, p_idx)] = ("line", [i0, i0 + 1, i1, i1 + 1])
            elif isinstance(prim, CubicBezier):
                i0 = _add_pt(fid, prim.p0, True)
                i1 = _add_pt(fid, prim.p1, False)
                i2 = _add_pt(fid, prim.p2, False)
                i3 = _add_pt(fid, prim.p3, True)
                prim_map[(fid, p_idx)] = (
                    "cubic",
                    [i0, i0 + 1, i1, i1 + 1, i2, i2 + 1, i3, i3 + 1],
                )
            elif isinstance(prim, CircularArc):
                ic = _add_pt(fid, prim.center, False)
                ir = len(coords)
                coords.append(float(prim.radius))
                locked_mask.append(False)
                i0, i1 = _add_pt(fid, prim.p0, True), _add_pt(fid, prim.p1, True)
                prim_map[(fid, p_idx)] = ("arc", [ic, ic + 1, ir, i0, i0 + 1, i1, i1 + 1])
            elif isinstance(prim, CirclePrimitive):
                ic = _add_pt(fid, prim.center, False)
                ir = len(coords)
                coords.append(float(prim.radius))
                locked_mask.append(False)
                prim_map[(fid, p_idx)] = ("circle", [ic, ic + 1, ir])

    return np.asarray(coords, dtype=np.float64), prim_map, locked_mask


def unpack_primitives(
    theta: np.ndarray,
    face_primitives: dict[int, list[Primitive]],
    prim_map: dict[tuple[int, int], tuple[str, list[int]]],
) -> dict[int, list[Primitive]]:
    """Reconstruct primitive objects from optimized parameter vector theta."""
    out: dict[int, list[Primitive]] = {}
    for fid, prims in face_primitives.items():
        new_list: list[Primitive] = []
        for p_idx, prim in enumerate(prims):
            entry = prim_map.get((fid, p_idx))
            if entry is None:
                new_list.append(prim)
                continue
            kind, idx = entry
            if kind == "line":
                p0 = (float(theta[idx[0]]), float(theta[idx[1]]))
                p1 = (float(theta[idx[2]]), float(theta[idx[3]]))
                new_list.append(LineSegment(p0, p1))
            elif kind == "cubic":
                new_list.append(
                    CubicBezier(
                        (float(theta[idx[0]]), float(theta[idx[1]])),
                        (float(theta[idx[2]]), float(theta[idx[3]])),
                        (float(theta[idx[4]]), float(theta[idx[5]])),
                        (float(theta[idx[6]]), float(theta[idx[7]])),
                    )
                )
            elif kind == "arc" and isinstance(prim, CircularArc):
                cx, cy = float(theta[idx[0]]), float(theta[idx[1]])
                r = max(1.0, float(theta[idx[2]]))
                p0 = (float(theta[idx[3]]), float(theta[idx[4]]))
                p1 = (float(theta[idx[5]]), float(theta[idx[6]]))
                th0 = math.atan2(p0[1] - cy, p0[0] - cx)
                th1 = math.atan2(p1[1] - cy, p1[0] - cx)
                new_list.append(CircularArc((cx, cy), r, th0, th1, p0, p1))
            elif kind == "circle":
                cx, cy = float(theta[idx[0]]), float(theta[idx[1]])
                new_list.append(CirclePrimitive((cx, cy), max(1.0, float(theta[idx[2]]))))
            else:
                new_list.append(prim)
        out[fid] = new_list
    return out


__all__ = ["cubic_xing_penalty", "pack_primitives", "unpack_primitives"]
