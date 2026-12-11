"""3-layer sub-pixel curve smoother with Taubin smoothing and G1 Bezier fitting."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.export.svg_planar_exporter import BezierSegment
from kurva_core.topology.bezier_fitter import enforce_g1_joints, fit_subchain_recursive
from kurva_core.topology.planar_graph import PlanarGraph, SharedEdge


def bilinear_sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinearly sample (C, H, W) field at (N, 2) x,y coordinates."""
    _, h, w = field.shape
    xs = np.clip(pts[:, 0] - 0.5, 0.0, w - 1.0)
    ys = np.clip(pts[:, 1] - 0.5, 0.0, h - 1.0)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xs - x0)[None, :]
    wy = (ys - y0)[None, :]
    vals = (
        field[:, y0, x0] * (1.0 - wx) * (1.0 - wy)
        + field[:, y0, x1] * wx * (1.0 - wy)
        + field[:, y1, x0] * (1.0 - wx) * wy
        + field[:, y1, x1] * wx * wy
    )
    return vals.T


def _sample_scalar(grid: np.ndarray, x: float, y: float) -> float:
    h, w = grid.shape
    xi = int(np.clip(round(x - 0.5), 0, w - 1))
    yi = int(np.clip(round(y - 0.5), 0, h - 1))
    return float(grid[yi, xi])


def apply_subpixel_alpha_offset(
    pts: np.ndarray,
    alpha_field: np.ndarray | None,
    oklab_L: np.ndarray | None,
    *,
    is_closed: bool,
) -> np.ndarray:
    """Shift interior crack-edge vertices using alpha_field and Oklab luminance ratios."""
    out = pts.astype(np.float64, copy=True)
    n = len(out)
    if n < 3 or (alpha_field is None and oklab_L is None):
        return out
    h, w = alpha_field.shape if alpha_field is not None else oklab_L.shape
    start_i = 0 if is_closed else 1
    end_i = n if is_closed else n - 1
    for i in range(start_i, end_i):
        vx, vy = out[i]
        if vx <= 0.0 or vx >= w or vy <= 0.0 or vy >= h:
            continue
        p_prev = pts[(i - 1) % n]
        p_next = pts[(i + 1) % n]
        tang = p_next - p_prev
        t_len = float(np.hypot(tang[0], tang[1]))
        if t_len < 1e-6:
            continue
        nx, ny = -tang[1] / t_len, tang[0] / t_len
        delta = 0.0
        if alpha_field is not None:
            ap = _sample_scalar(alpha_field, vx + 0.5 * nx, vy + 0.5 * ny)
            am = _sample_scalar(alpha_field, vx - 0.5 * nx, vy - 0.5 * ny)
            delta += 0.8 * (ap - am)
        if oklab_L is not None and abs(delta) < 0.05:
            lp = _sample_scalar(oklab_L, vx + 0.8 * nx, vy + 0.8 * ny)
            lm = _sample_scalar(oklab_L, vx - 0.8 * nx, vy - 0.8 * ny)
            denom = lp - lm
            if abs(denom) > 0.04:
                x0, x1 = int(np.clip(vx - 1, 0, w - 1)), int(np.clip(vx, 0, w - 1))
                y0, y1 = int(np.clip(vy - 1, 0, h - 1)), int(np.clip(vy, 0, h - 1))
                l_avg = 0.25 * (
                    float(oklab_L[y0, x0]) + float(oklab_L[y0, x1])
                    + float(oklab_L[y1, x0]) + float(oklab_L[y1, x1])
                )
                delta += 0.45 * ((l_avg - 0.5 * (lp + lm)) / denom)
        delta = float(np.clip(delta, -0.45, 0.45))
        out[i, 0] = np.clip(vx + delta * nx, 0.0, float(w))
        out[i, 1] = np.clip(vy + delta * ny, 0.0, float(h))
    return out


def detect_locked_corners(
    pts: np.ndarray,
    sampled: np.ndarray | None,
    *,
    corner_angle_deg: float = 115.0,
    is_closed: bool = False,
) -> list[int]:
    """Lock endpoints plus geometric corners fused with ONNX corner scores."""
    n = len(pts)
    if n <= 4:
        return [0, n - 1] if n >= 2 else [0]
    corners: set[int] = set()
    if not is_closed:
        corners.add(0)
        corners.add(n - 1)
    step = max(2, min(4, n // 8))
    cos_thresh = math.cos(math.radians(180.0 - corner_angle_deg))
    for i in range(0 if is_closed else step, n if is_closed else n - step):
        v1 = pts[i] - pts[(i - step) % n]
        v2 = pts[(i + step) % n] - pts[i]
        n1, n2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_turn = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))
        geom_corner = cos_turn < cos_thresh
        neural_score = 0.0
        if sampled is not None and sampled.shape[1] >= 7:
            neural_score = max(float(sampled[i, 5]), float(sampled[i, 6]))
        if geom_corner or (neural_score >= 0.45 and cos_turn < 0.85):
            corners.add(i)
    if not corners:
        corners.add(0)
        corners.add(n - 1)
    return sorted(corners)


def taubin_smooth_chain(
    pts: np.ndarray,
    locked: list[int],
    *,
    w: int,
    h: int,
    iters: int = 5,
    lam: float = 0.5,
    mu: float = -0.53,
    is_closed: bool = False,
) -> np.ndarray:
    """Apply shrinkage-free two-step Taubin smoothing keeping locked vertices fixed."""
    out = pts.astype(np.float64, copy=True)
    n = len(out)
    if n < 4:
        return out
    lock_mask = np.zeros(n, dtype=bool)
    lock_mask[locked] = True
    lock_mask |= (out[:, 0] <= 0.0) | (out[:, 0] >= w) | (out[:, 1] <= 0.0) | (out[:, 1] >= h)
    for _ in range(iters):
        for factor in (lam, mu):
            nxt = out.copy()
            for i in range(n):
                if lock_mask[i] or (not is_closed and (i == 0 or i == n - 1)):
                    continue
                avg = 0.5 * (out[(i - 1) % n] + out[(i + 1) % n])
                nxt[i] = out[i] + factor * (avg - out[i])
            out = nxt
    out[:, 0] = np.clip(out[:, 0], 0.0, float(w))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(h))
    return out


def smooth_and_fit_edge(
    edge: SharedEdge,
    *,
    alpha_field: np.ndarray | None,
    oklab_L: np.ndarray | None,
    field: np.ndarray | None,
    w: int,
    h: int,
    corner_angle_deg: float = 115.0,
    bezier_tolerance_px: float = 0.60,
    allow_primitive_snap: bool = True,
) -> int:
    """Apply 3-layer sub-pixel smoothing and G1 Bezier fitting to one SharedEdge."""
    pts = apply_subpixel_alpha_offset(edge.points, alpha_field, oklab_L, is_closed=edge.is_closed)
    sampled = bilinear_sample(field, pts) if field is not None else None
    corners = detect_locked_corners(
        pts, sampled, corner_angle_deg=corner_angle_deg, is_closed=edge.is_closed
    )
    smoothed = taubin_smooth_chain(pts, corners, w=w, h=h, is_closed=edge.is_closed)
    segs: list[BezierSegment] = []
    snapped = 0
    if edge.is_closed and len(corners) >= 1:
        shifted = np.roll(smoothed, -corners[0], axis=0)
        shifted = np.vstack([shifted, shifted[:1]])
        rel_c = sorted(
            set([0] + [(c - corners[0]) % len(smoothed) for c in corners] + [len(smoothed)])
        )
        for c0, c1 in zip(rel_c[:-1], rel_c[1:]):
            if c1 > c0:
                sub, sn = fit_subchain_recursive(
                    shifted[c0 : c1 + 1],
                    bezier_tolerance_px,
                    allow_primitive_snap=allow_primitive_snap,
                )
                segs.extend(enforce_g1_joints(sub))
                snapped += sn
    else:
        for c0, c1 in zip(corners[:-1], corners[1:]):
            if c1 > c0:
                sub, sn = fit_subchain_recursive(
                    smoothed[c0 : c1 + 1],
                    bezier_tolerance_px,
                    allow_primitive_snap=allow_primitive_snap,
                )
                segs.extend(enforce_g1_joints(sub))
                snapped += sn
    edge.points = smoothed
    edge.primitives = segs
    return snapped


def smooth_planar_graph(
    graph: PlanarGraph,
    *,
    alpha_field: np.ndarray | None = None,
    oklab_L: np.ndarray | None = None,
    field: np.ndarray | None = None,
    corner_angle_deg: float = 115.0,
    bezier_tolerance_px: float = 0.60,
    allow_primitive_snap: bool = True,
) -> int:
    """Smooth every SharedEdge once so shared boundaries stay watertight."""
    total_snapped = 0
    for edge in graph.edges:
        total_snapped += smooth_and_fit_edge(
            edge,
            alpha_field=alpha_field,
            oklab_L=oklab_L,
            field=field,
            w=graph.width,
            h=graph.height,
            corner_angle_deg=corner_angle_deg,
            bezier_tolerance_px=bezier_tolerance_px,
            allow_primitive_snap=allow_primitive_snap,
        )
    return total_snapped
