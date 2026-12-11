"""Sub-pixel chain smoothing, strict primitive snapping, and cubic Bezier fitting."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.export.svg_planar_exporter import BezierSegment


def bilinear_sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinearly sample an (H, W, C) field at (x, y) coordinates."""
    h, w, _ = field.shape
    x = np.clip(pts[:, 0], 0.0, float(w - 1))
    y = np.clip(pts[:, 1], 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]
    v00 = field[y0, x0].astype(np.float32)
    v10 = field[y0, x1].astype(np.float32)
    v01 = field[y1, x0].astype(np.float32)
    v11 = field[y1, x1].astype(np.float32)
    return (1 - wx) * (1 - wy) * v00 + wx * (1 - wy) * v10 + (1 - wx) * wy * v01 + wx * wy * v11


def find_corners(pts: np.ndarray, sampled: np.ndarray | None, thresh: float = 0.45) -> list[int]:
    """Lock endpoints plus neural corner hits and sharp geometric turns."""
    n = len(pts)
    if n <= 3:
        return [0, n - 1]
    corners = [0]
    for i in range(1, n - 1):
        neural_hit = (
            sampled is not None and max(float(sampled[i, 5]), float(sampled[i, 6])) >= thresh
        )
        v1 = pts[i] - pts[max(0, i - 2)]
        v2 = pts[min(n - 1, i + 2)] - pts[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        sharp = (
            n1 > 1e-4
            and n2 > 1e-4
            and float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)) < 0.78
        )
        if (neural_hit or sharp) and (i - corners[-1] >= 2) and (n - 1 - i >= 2):
            corners.append(i)
    corners.append(n - 1)
    return corners


def smooth_chain(
    pts: np.ndarray,
    corners: list[int],
    sampled: np.ndarray | None,
    w: int,
    h: int,
) -> np.ndarray:
    """Smooth stair-stepped interior points along predicted tangents with locked endpoints."""
    out = pts.astype(np.float32).copy()
    n = len(out)
    if n <= 2:
        return out
    locked = np.zeros(n, dtype=bool)
    locked[corners] = True
    locked |= (out[:, 0] <= 0.0) | (out[:, 0] >= w) | (out[:, 1] <= 0.0) | (out[:, 1] >= h)
    for _ in range(2):
        nxt = out.copy()
        nxt[1:-1] = 0.5 * out[1:-1] + 0.25 * (out[:-2] + out[2:])
        if sampled is not None:
            tang = sampled[1:-1, 1:3]
            unit_t = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6)
            delta = nxt[1:-1] - out[1:-1]
            proj = np.sum(delta * unit_t, axis=1, keepdims=True) * unit_t
            nxt[1:-1] = out[1:-1] + 0.65 * delta + 0.20 * proj
        nxt[locked] = out[locked]
        out = nxt
    return out


def _fit_line(pts: np.ndarray) -> bool:
    p0, p3 = pts[0], pts[-1]
    chord = p3 - p0
    length = float(np.linalg.norm(chord))
    if length < 1e-5:
        return True
    unit = chord / length
    rel = pts - p0
    perp = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
    return float(np.max(perp)) < 0.15


def _fit_circle_arc(pts: np.ndarray) -> list[BezierSegment] | None:
    """Snap to cubic circle arc(s) only when radial residual is strictly < 0.15 px."""
    if len(pts) < 8:
        return None
    x, y = pts[:, 0], pts[:, 1]
    a_mat = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b_vec = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx * cx + cy * cy
    if r2 <= 4.0:
        return None
    radius = math.sqrt(r2)
    if radius > 500.0:
        return None
    radial_err = float(np.max(np.abs(np.hypot(x - cx, y - cy) - radius)))
    if radial_err >= 0.15:
        return None
    angles = np.unwrap(np.arctan2(y - cy, x - cx))
    diffs = np.diff(angles)
    if not (np.all(diffs >= -0.05) or np.all(diffs <= 0.05)):
        return None
    sweep = float(angles[-1] - angles[0])
    if abs(sweep) < 0.35 or abs(sweep) > 2.0 * math.pi + 0.05:
        return None
    n_arcs = max(1, int(math.ceil(abs(sweep) / (math.pi / 2.0))))
    step = sweep / n_arcs
    k = (4.0 / 3.0) * math.tan(step / 4.0)
    segs: list[BezierSegment] = []
    for i in range(n_arcs):
        t0 = float(angles[0]) + i * step
        t1 = t0 + step
        c0, s0 = math.cos(t0), math.sin(t0)
        c1, s1 = math.cos(t1), math.sin(t1)
        p0 = (cx + radius * c0, cy + radius * s0)
        p3 = (cx + radius * c1, cy + radius * s1)
        p1 = (p0[0] - k * radius * s0, p0[1] + k * radius * c0)
        p2 = (p3[0] + k * radius * s1, p3[1] - k * radius * c1)
        segs.append(BezierSegment(p0, p1, p2, p3, is_line=False))
    return segs


def _fit_cubic_single(pts: np.ndarray) -> tuple[BezierSegment, float, int]:
    p0, p3 = pts[0], pts[-1]
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(d))
    if total < 1e-5 or len(pts) <= 2:
        p1 = p0 + (p3 - p0) / 3.0
        p2 = p0 + 2.0 * (p3 - p0) / 3.0
        return BezierSegment(tuple(p0), tuple(p1), tuple(p2), tuple(p3)), 0.0, 0
    u = np.concatenate([[0.0], np.cumsum(d) / total])
    t1 = pts[min(2, len(pts) - 1)] - p0
    t2 = pts[max(0, len(pts) - 3)] - p3
    t1 = t1 / (float(np.linalg.norm(t1)) + 1e-6)
    t2 = t2 / (float(np.linalg.norm(t2)) + 1e-6)
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * ((1 - u) ** 2) * u, 3 * (1 - u) * (u ** 2), u ** 3
    a1, a2 = b1[:, None] * t1[None, :], b2[:, None] * t2[None, :]
    rhs = pts - (b0[:, None] * p0 + b1[:, None] * p0 + b2[:, None] * p3 + b3[:, None] * p3)
    c00, c01, c11 = float(np.sum(a1 * a1)), float(np.sum(a1 * a2)), float(np.sum(a2 * a2))
    det = c00 * c11 - c01 * c01
    chord_len = float(np.linalg.norm(p3 - p0))
    if abs(det) > 1e-6:
        x0, x1 = float(np.sum(a1 * rhs)), float(np.sum(a2 * rhs))
        a_1, a_2 = (c11 * x0 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det
        if a_1 < 1e-3 or a_2 < 1e-3 or a_1 > chord_len * 1.5 or a_2 > chord_len * 1.5:
            a_1 = a_2 = chord_len / 3.0
    else:
        a_1 = a_2 = chord_len / 3.0
    p1, p2 = p0 + a_1 * t1, p3 + a_2 * t2
    eval_pts = b0[:, None] * p0 + b1[:, None] * p1 + b2[:, None] * p2 + b3[:, None] * p3
    errs = np.linalg.norm(pts - eval_pts, axis=1)
    split_idx = int(np.argmax(errs))
    seg = BezierSegment(
        (float(p0[0]), float(p0[1])),
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1])),
        (float(p3[0]), float(p3[1])),
        is_line=False,
    )
    return seg, float(errs[split_idx]), split_idx


def fit_subchain(
    pts: np.ndarray, tol: float = 0.35, depth: int = 0
) -> tuple[list[BezierSegment], int]:
    """Fit strict line, strict circle arc, or recursive cubic Bezier segments."""
    if _fit_line(pts):
        p0, p3 = pts[0], pts[-1]
        p1, p2 = p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0
        return [
            BezierSegment(
                (float(p0[0]), float(p0[1])),
                (float(p1[0]), float(p1[1])),
                (float(p2[0]), float(p2[1])),
                (float(p3[0]), float(p3[1])),
                is_line=True,
            )
        ], 1
    arc = _fit_circle_arc(pts)
    if arc is not None:
        return arc, len(arc)
    seg, err, split_idx = _fit_cubic_single(pts)
    if err <= tol or depth >= 4 or len(pts) <= 4 or split_idx <= 0 or split_idx >= len(pts) - 1:
        return [seg], 0
    left, sl = fit_subchain(pts[: split_idx + 1], tol, depth + 1)
    right, sr = fit_subchain(pts[split_idx:], tol, depth + 1)
    return left + right, sl + sr
