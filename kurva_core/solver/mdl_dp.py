"""Sub-Solver 3B: Windowed Global MDL Dynamic Programming curve fitter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kurva_core.solver.levien_quartic import CurveMomentsPrefix, fit_g1_cubic_quartic
from kurva_core.solver.primitives import (
    CirclePrimitive,
    CircularArc,
    CubicBezier,
    EllipsePrimitive,
    LineSegment,
    Primitive,
    fit_circle_taubin_fast,
    fit_circle_taubin_odf,
    fit_ellipse_odf,
    fit_rounded_rect,
    primitive_perp_residuals,
)
from kurva_core.solver.subpixel_lbfgs import RefinedChain


@dataclass(frozen=True, slots=True)
class FittedChain:
    """Optimal MDL primitive sequence for a refined boundary chain."""

    primitives: list[Primitive]
    total_cost: float
    is_whole_shape: bool


def _sample_prob(prob_map: np.ndarray, pt: np.ndarray) -> float:
    h, w = prob_map.shape
    x = int(np.clip(round(float(pt[0]) - 0.5), 0, w - 1))
    y = int(np.clip(round(float(pt[1]) - 0.5), 0, h - 1))
    return float(np.clip(prob_map[y, x], 1e-4, 1.0 - 1e-4))


def _fit_segment_candidates(
    pts: np.ndarray,
    moments: CurveMomentsPrefix,
    i: int,
    j: int,
) -> list[Primitive]:
    """Generate candidate primitives for sub-chain pts[i : j+1]."""
    sub = pts[i : j + 1]
    p0 = (float(sub[0, 0]), float(sub[0, 1]))
    p1 = (float(sub[-1, 0]), float(sub[-1, 1]))
    cands: list[Primitive] = [LineSegment(p0=p0, p1=p1)]
    if sub.shape[0] < 4:
        return cands

    # Tangent estimates at endpoints
    t0 = sub[min(2, sub.shape[0] - 1)] - sub[0]
    t1 = sub[-1] - sub[max(0, sub.shape[0] - 3)]
    area = moments.segment_area(i, j)
    b0, b1, b2, b3 = fit_g1_cubic_quartic(sub, t0, t1, target_area=area)
    cands.append(
        CubicBezier(
            p0=(float(b0[0]), float(b0[1])),
            p1=(float(b1[0]), float(b1[1])),
            p2=(float(b2[0]), float(b2[1])),
            p3=(float(b3[0]), float(b3[1])),
        )
    )

    if sub.shape[0] >= 6:
        cx, cy, r = fit_circle_taubin_fast(sub)
        if 1.0 <= r <= 1e4:
            th0 = math.atan2(p0[1] - cy, p0[0] - cx)
            th1 = math.atan2(p1[1] - cy, p1[0] - cx)
            cands.append(
                CircularArc(center=(cx, cy), radius=r, theta0=th0, theta1=th1, p0=p0, p1=p1)
            )
    return cands


def _try_whole_shape_primitives(
    pts: np.ndarray,
    sigma_perp: np.ndarray,
    lambda_mdl: float,
) -> tuple[Primitive | None, float]:
    """Evaluate closed Circle, Ellipse, and RoundedRect whole-shape primitives."""
    if pts.shape[0] < 8:
        return None, float("inf")

    cx, cy, r = fit_circle_taubin_odf(pts)
    circle = CirclePrimitive(center=(cx, cy), radius=r)

    ecx, ecy, rx, ry, ang = fit_ellipse_odf(pts)
    ellipse = EllipsePrimitive(center=(ecx, ecy), rx=rx, ry=ry, angle=ang)

    rrect = fit_rounded_rect(pts)

    best_prim: Primitive | None = None
    best_cost = float("inf")
    inv_var = 1.0 / np.maximum(sigma_perp * sigma_perp, 1e-4)
    for prim in (circle, ellipse, rrect):
        res = primitive_perp_residuals(prim, pts)
        cost = 0.5 * float(np.sum((res * res) * inv_var)) + lambda_mdl * prim.bits
        if cost < best_cost:
            best_cost = cost
            best_prim = prim
    return best_prim, best_cost


def solve_mdl_dp(
    chain: RefinedChain,
    prob_c0: np.ndarray,
    w_max: int = 48,
    lambda_mdl: float = 0.45,
    eta_junc: float = 1.5,
) -> FittedChain:
    """Solve windowed O(N * W_max) Global MDL Dynamic Programming on a refined chain."""
    pts = chain.points
    sig = chain.sigma_perp
    n = pts.shape[0]
    if n < 2:
        return FittedChain(primitives=[], total_cost=0.0, is_whole_shape=False)
    if n == 2:
        p0 = (float(pts[0, 0]), float(pts[0, 1]))
        p1 = (float(pts[1, 0]), float(pts[1, 1]))
        return FittedChain(
            primitives=[LineSegment(p0=p0, p1=p1)],
            total_cost=lambda_mdl * 32.0,
            is_whole_shape=False,
        )

    # For closed cycles without locked vertices, cut at highest corner-probability vertex
    whole_prim: Primitive | None = None
    whole_cost = float("inf")
    if chain.closed:
        whole_prim, whole_cost = _try_whole_shape_primitives(pts, sig, lambda_mdl)
        corner_scores = [_sample_prob(prob_c0, pts[k]) for k in range(n)]
        cut = int(np.argmax(corner_scores))
        pts = np.vstack([np.roll(pts, -cut, axis=0), pts[cut : cut + 1]])
        sig = np.concatenate([np.roll(sig, -cut), sig[cut : cut + 1]])
        n = pts.shape[0]

    moments = CurveMomentsPrefix(pts)
    inv_var = 1.0 / np.maximum(sig * sig, 1e-4)

    dp = np.full(n, float("inf"), dtype=np.float64)
    dp[0] = 0.0
    backptr: list[tuple[int, Primitive] | None] = [None] * n

    junc_terms = [
        -eta_junc * math.log(_sample_prob(prob_c0, pts[i])) if i > 0 else 0.0 for i in range(n)
    ]

    for j in range(1, n):
        i_start = max(0, j - w_max)
        for i in range(i_start, j):
            sub_pts = pts[i : j + 1]
            sub_inv = inv_var[i : j + 1]
            p0 = (float(sub_pts[0, 0]), float(sub_pts[0, 1]))
            p1 = (float(sub_pts[-1, 0]), float(sub_pts[-1, 1]))
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-8:
                line_res = np.hypot(sub_pts[:, 0] - p0[0], sub_pts[:, 1] - p0[1])
            else:
                nx, ny = -dy / seg_len, dx / seg_len
                line_res = np.abs((sub_pts[:, 0] - p0[0]) * nx + (sub_pts[:, 1] - p0[1]) * ny)
            junc_term = junc_terms[i]
            line_cand = LineSegment(p0=p0, p1=p1)
            if (
                sub_pts.shape[0] < 4
                or float(np.max(line_res)) < 0.25
                or (j - i > 10 and (j - i) % 4 != 0)
            ):
                cands: list[Primitive] = [line_cand]
            else:
                cands = _fit_segment_candidates(pts, moments, i, j)
            for cand in cands:
                res = line_res if cand is line_cand else primitive_perp_residuals(cand, sub_pts)
                data_term = 0.5 * float(np.sum((res * res) * sub_inv))
                cand_cost = dp[i] + data_term + lambda_mdl * cand.bits + junc_term
                if cand_cost < dp[j]:
                    dp[j] = cand_cost
                    backptr[j] = (i, cand)

    piecewise_cost = float(dp[n - 1])
    if whole_prim is not None and whole_cost <= piecewise_cost:
        return FittedChain(primitives=[whole_prim], total_cost=whole_cost, is_whole_shape=True)

    prims: list[Primitive] = []
    curr = n - 1
    while curr > 0 and backptr[curr] is not None:
        prev_idx, prim = backptr[curr]  # type: ignore[misc]
        prims.append(prim)
        curr = prev_idx
    prims.reverse()
    return FittedChain(primitives=prims, total_cost=piecewise_cost, is_whole_shape=False)


__all__ = ["FittedChain", "solve_mdl_dp"]
