"""Sub-Solver 3A: Lightweight analysis-by-synthesis L-BFGS boundary refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class RefinedChain:
    """Sub-pixel refined boundary polyline with per-point posterior uncertainty."""

    points: np.ndarray  # (N, 2) float64
    sigma_perp: np.ndarray  # (N,) float64 posterior normal std
    normals: np.ndarray  # (N, 2) float64 unit normals
    closed: bool


def _bilinear_sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation at (xs, ys) in pixel coordinates."""
    h, w = arr.shape[:2]
    x_c = np.clip(xs - 0.5, 0.0, float(w - 1) - 1e-6)
    y_c = np.clip(ys - 0.5, 0.0, float(h - 1) - 1e-6)
    x0 = np.floor(x_c).astype(np.int32)
    y0 = np.floor(y_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x_c - x0
    fy = y_c - y0
    if arr.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    v00 = arr[y0, x0]
    v10 = arr[y0, x1]
    v01 = arr[y1, x0]
    v11 = arr[y1, x1]
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)


def _compute_normals(pts: np.ndarray, closed: bool) -> np.ndarray:
    """Compute unit normals along a polyline."""
    n = pts.shape[0]
    if n < 2:
        return np.zeros_like(pts)
    tangents = np.empty_like(pts)
    if closed and n >= 3:
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        if n > 2:
            tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
    t_unit = tangents / norms
    return np.stack([-t_unit[:, 1], t_unit[:, 0]], axis=1)


def _subsample_chain(
    points: list[tuple[float, float]], max_step: float = 2.0
) -> tuple[np.ndarray, bool]:
    """Subsample staircase pixel-corner points while preserving endpoints."""
    arr = np.asarray(points, dtype=np.float64)
    closed = arr.shape[0] >= 3 and np.allclose(arr[0], arr[-1])
    if closed:
        arr = arr[:-1]
    if arr.shape[0] <= 6:
        return arr, closed
    step = max(1, int(round(max_step)))
    idx = np.arange(0, arr.shape[0], step)
    if not closed and idx[-1] != arr.shape[0] - 1:
        idx = np.append(idx, arr.shape[0] - 1)
    return arr[idx], closed


def refine_chain_lbfgs(
    points: list[tuple[float, float]],
    field: np.ndarray,
    linear_rgb: np.ndarray,
    color_left: np.ndarray | None = None,
    color_right: np.ndarray | None = None,
    lock_start: bool = True,
    lock_end: bool = True,
    max_iter: int = 10,
) -> RefinedChain:
    """Refine boundary points along normals via 8-10 iter L-BFGS-B in Linear-RGB + UDF."""
    pts, closed = _subsample_chain(points)
    n = pts.shape[0]
    normals = _compute_normals(pts, closed)
    if n < 3:
        return RefinedChain(
            points=pts,
            sigma_perp=np.full(n, 0.25, dtype=np.float64),
            normals=normals,
            closed=closed,
        )

    udf = field[..., 0].astype(np.float64)
    alpha_edge = field[..., 9].astype(np.float64)
    sigma_pos = field[..., 10].astype(np.float64)
    lin = linear_rgb.astype(np.float64)

    a_s = np.clip(_bilinear_sample(alpha_edge, pts[:, 0], pts[:, 1]), 0.05, 1.0)
    sig_s = np.clip(_bilinear_sample(sigma_pos, pts[:, 0], pts[:, 1]), 0.04, 2.5)
    weights = a_s / (sig_s * sig_s)

    if color_left is None:
        c_l = np.median(
            _bilinear_sample(lin, pts[:, 0] + 2.5 * normals[:, 0], pts[:, 1] + 2.5 * normals[:, 1]),
            axis=0,
        )
    else:
        c_l = color_left
    if color_right is None:
        c_r = np.median(
            _bilinear_sample(lin, pts[:, 0] - 2.5 * normals[:, 0], pts[:, 1] - 2.5 * normals[:, 1]),
            axis=0,
        )
    else:
        c_r = color_right
    target_mid = 0.5 * (c_l + c_r)
    contrast_sq = float(np.sum((c_l - c_r) ** 2))

    fairness_w = 0.35 * float(np.median(weights))
    bounds = [(-1.5, 1.5)] * n
    if not closed:
        if lock_start:
            bounds[0] = (0.0, 0.0)
        if lock_end:
            bounds[-1] = (0.0, 0.0)

    def _objective(d: np.ndarray) -> float:
        cand = pts + d[:, None] * normals
        u_val = _bilinear_sample(udf, cand[:, 0], cand[:, 1])
        loss = 0.5 * float(np.sum(weights * (u_val * u_val)))
        if contrast_sq > 1e-4:
            rgb_val = _bilinear_sample(lin, cand[:, 0], cand[:, 1])
            diff = rgb_val - target_mid[None, :]
            loss += (4.0 / contrast_sq) * float(np.sum(weights * np.sum(diff * diff, axis=1)))
        if closed:
            lap = np.roll(d, -1) - 2.0 * d + np.roll(d, 1)
            loss += 0.5 * fairness_w * float(np.sum(lap * lap))
        else:
            lap = d[2:] - 2.0 * d[1:-1] + d[:-2]
            loss += 0.5 * fairness_w * float(np.sum(lap * lap))
        return loss

    res = minimize(
        _objective,
        np.zeros(n, dtype=np.float64),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1e-6},
    )
    d_opt = res.x
    refined_pts = pts + d_opt[:, None] * normals
    refined_normals = _compute_normals(refined_pts, closed)

    # Estimate posterior positional std from local Hessian curvature
    u_grad_x = _bilinear_sample(udf, refined_pts[:, 0] + 0.5, refined_pts[:, 1]) - _bilinear_sample(
        udf, refined_pts[:, 0] - 0.5, refined_pts[:, 1]
    )
    u_grad_y = _bilinear_sample(udf, refined_pts[:, 0], refined_pts[:, 1] + 0.5) - _bilinear_sample(
        udf, refined_pts[:, 0], refined_pts[:, 1] - 0.5
    )
    grad_n2 = np.maximum(u_grad_x * u_grad_x + u_grad_y * u_grad_y, 0.1)
    hess_diag = weights * grad_n2 + 2.0 * fairness_w
    sigma_perp = np.clip(1.0 / np.sqrt(np.maximum(hess_diag, 1e-3)), 0.03, 1.5)
    return RefinedChain(
        points=refined_pts,
        sigma_perp=sigma_perp,
        normals=refined_normals,
        closed=closed,
    )


__all__ = ["RefinedChain", "refine_chain_lbfgs"]
