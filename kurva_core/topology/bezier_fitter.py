"""Guarded primitive snapping and G1 cubic Bezier fitting for smoothed chains."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.export.svg_planar_exporter import BezierSegment


def _eval_cubic(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: np.ndarray
) -> np.ndarray:
    u = 1.0 - t
    return (
        (u ** 3)[:, None] * p0
        + (3.0 * (u ** 2) * t)[:, None] * p1
        + (3.0 * u * (t ** 2))[:, None] * p2
        + (t ** 3)[:, None] * p3
    )


def _fit_cubic_single(pts: np.ndarray) -> tuple[BezierSegment, float, int]:
    p0, p3 = pts[0], pts[-1]
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total < 1e-6:
        q0 = (float(p0[0]), float(p0[1]))
        q3 = (float(p3[0]), float(p3[1]))
        return BezierSegment(q0, q0, q3, q3, True), 0.0, len(pts) // 2
    t = s / total
    t1 = pts[min(2, len(pts) - 1)] - pts[0]
    t2 = pts[-1] - pts[max(0, len(pts) - 3)]
    n1, n2 = float(np.hypot(t1[0], t1[1])), float(np.hypot(t2[0], t2[1]))
    chord = p3 - p0
    chord_l = max(float(np.hypot(chord[0], chord[1])), 1e-6)
    u1 = t1 / n1 if n1 > 1e-6 else chord / chord_l
    u2 = t2 / n2 if n2 > 1e-6 else chord / chord_l
    p1 = p0 + u1 * (total / 3.0)
    p2 = p3 - u2 * (total / 3.0)
    errs = np.linalg.norm(_eval_cubic(p0, p1, p2, p3, t) - pts, axis=1)
    idx = int(np.argmax(errs))
    seg = BezierSegment(
        (float(p0[0]), float(p0[1])),
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1])),
        (float(p3[0]), float(p3[1])),
        False,
    )
    return seg, float(errs[idx]), idx


def _fit_line_guarded(pts: np.ndarray, tol: float = 0.15) -> bool:
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    length = float(np.hypot(v[0], v[1]))
    if length < 1e-6:
        return True
    res = np.abs(v[0] * (pts[:, 1] - p0[1]) - v[1] * (pts[:, 0] - p0[0])) / length
    return float(np.max(res)) < tol


def _fit_circle_guarded(pts: np.ndarray, tol: float = 0.15) -> list[BezierSegment] | None:
    if len(pts) < 8:
        return None
    x, y = pts[:, 0], pts[:, 1]
    mat = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    sol, _, _, _ = np.linalg.lstsq(mat, x * x + y * y, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 1e-9))
    if r < 2.0 or r > 2000.0 or float(np.max(np.abs(np.hypot(x - cx, y - cy) - r))) >= tol:
        return None
    a0 = math.atan2(y[0] - cy, x[0] - cx)
    a1 = math.atan2(y[-1] - cy, x[-1] - cx)
    da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    if abs(da) < 0.15 or abs(da) > math.pi * 0.9:
        return None
    k = (4.0 / 3.0) * math.tan(da / 4.0)
    p0, p3 = pts[0], pts[-1]
    p1 = (float(p0[0] - k * (p0[1] - cy)), float(p0[1] + k * (p0[0] - cx)))
    p2 = (float(p3[0] + k * (p3[1] - cy)), float(p3[1] - k * (p3[0] - cx)))
    return [
        BezierSegment((float(p0[0]), float(p0[1])), p1, p2, (float(p3[0]), float(p3[1])), False)
    ]


def fit_subchain_recursive(
    pts: np.ndarray,
    tol: float,
    depth: int = 0,
    allow_primitive_snap: bool = True,
) -> tuple[list[BezierSegment], int]:
    """Fit guarded line/circle primitives or recursive cubic Beziers within tol."""
    if len(pts) <= 2 or (allow_primitive_snap and _fit_line_guarded(pts, 0.15)):
        p0, p3 = pts[0], pts[-1]
        q0, q3 = (float(p0[0]), float(p0[1])), (float(p3[0]), float(p3[1]))
        return [BezierSegment(q0, q0, q3, q3, True)], int(len(pts) > 2)
    if allow_primitive_snap:
        arc = _fit_circle_guarded(pts, 0.15)
        if arc is not None:
            return arc, 1
    seg, err, split = _fit_cubic_single(pts)
    if err <= tol or depth >= 4 or len(pts) < 5:
        return [seg], 0
    split = max(2, min(len(pts) - 3, split))
    l_segs, l_snap = fit_subchain_recursive(
        pts[: split + 1], tol, depth + 1, allow_primitive_snap=allow_primitive_snap
    )
    r_segs, r_snap = fit_subchain_recursive(
        pts[split:], tol, depth + 1, allow_primitive_snap=allow_primitive_snap
    )
    return l_segs + r_segs, l_snap + r_snap


def enforce_g1_joints(segs: list[BezierSegment]) -> list[BezierSegment]:
    """Enforce G1 tangent handle collinearity across non-corner Bezier joints."""
    if len(segs) < 2:
        return segs
    out = list(segs)
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        if a.is_line or b.is_line:
            continue
        jx, jy = a.p3
        vx_in, vy_in = jx - a.p2[0], jy - a.p2[1]
        vx_out, vy_out = b.p1[0] - jx, b.p1[1] - jy
        lin, lout = math.hypot(vx_in, vy_in), math.hypot(vx_out, vy_out)
        if lin < 1e-6 or lout < 1e-6:
            continue
        tx = vx_in / lin + vx_out / lout
        ty = vy_in / lin + vy_out / lout
        tl = math.hypot(tx, ty)
        if tl < 1e-6:
            continue
        tx, ty = tx / tl, ty / tl
        out[i] = BezierSegment(a.p0, a.p1, (jx - tx * lin, jy - ty * lin), a.p3, False)
        out[i + 1] = BezierSegment(b.p0, (jx + tx * lout, jy + ty * lout), b.p2, b.p3, False)
    return out
