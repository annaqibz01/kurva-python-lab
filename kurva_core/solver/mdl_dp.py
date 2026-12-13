"""Stage 6 BezierFitter math: chord-length parameterization, degree-adaptive fitDataFixedEnds, and DP merge/swap."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from kurva_core.topology.regions import Fragment

FloatArray = NDArray[np.float64]


def compute_chord_times(pts: FloatArray) -> FloatArray:
    """Compute cumulative chord-length parameterization t_j in [0, 1]."""
    n = len(pts)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    tot = float(cum[-1])
    if tot <= 1e-12:
        return np.linspace(0.0, 1.0, n, dtype=np.float64)
    return cum / tot


def eval_cubic(p0: FloatArray, p1: FloatArray, p2: FloatArray, p3: FloatArray, t: FloatArray) -> FloatArray:
    """Evaluate cubic Bezier at parameter vector t."""
    u = 1.0 - t
    return (
        (u ** 3)[:, None] * p0
        + (3.0 * (u ** 2) * t)[:, None] * p1
        + (3.0 * u * (t ** 2))[:, None] * p2
        + (t ** 3)[:, None] * p3
    )


def fit_data_fixed_ends(
    pts: FloatArray,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], float]:
    """Degree-adaptive fixed-ends cubic Bezier fit (k < 3 line, k == 3 quad elevation, k >= 4 damped LS)."""
    p0 = pts[0]
    p3 = pts[-1]
    k = len(pts) - 2
    t = compute_chord_times(pts)

    if k < 3:
        p1 = 0.75 * p0 + 0.25 * p3
        p2 = 0.25 * p0 + 0.75 * p3
    elif k == 3:
        # Fixed-ends quadratic (P0, Q1, P3) elevated to cubic
        u = 1.0 - t
        b1 = 2.0 * u * t
        rhs = pts - ((u ** 2)[:, None] * p0 + (t ** 2)[:, None] * p3)
        denom = max(float(np.dot(b1, b1)), 1e-12)
        q1 = (b1 @ rhs) / denom
        p1 = (1.0 / 3.0) * p0 + (2.0 / 3.0) * q1
        p2 = (2.0 / 3.0) * q1 + (1.0 / 3.0) * p3
    else:
        u = 1.0 - t
        b1 = 3.0 * (u ** 2) * t
        b2 = 3.0 * u * (t ** 2)
        base = (u ** 3)[:, None] * p0 + (t ** 3)[:, None] * p3
        rhs = pts - base
        # Solve 2x2 normal equations per coordinate with 1e-10 Tikhonov damping
        j = np.column_stack([b1, b2])
        jtj = j.T @ j + 1e-10 * np.eye(2, dtype=np.float64)
        ctrl = np.linalg.solve(jtj, j.T @ rhs)
        p1 = ctrl[0]
        p2 = ctrl[1]

    pred = eval_cubic(p0, p1, p2, p3, t)
    sse = float(np.sum((pts - pred) ** 2))
    return (
        (float(p0[0]), float(p0[1])),
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1])),
        (float(p3[0]), float(p3[1])),
        sse,
    )


def merge_and_swap_with_bps(
    pts: FloatArray,
    breakpoints: list[int],
    pinned_mask: list[bool],
    stat_thresh_initial: float,
    stat_thresh_final: float,
    max_iterations: int,
    is_closed: bool = True,
) -> tuple[
    list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], bool]],
    list[int],
]:
    """Run geometric stat_thresh DP merge/swap passes and return (fitted Bezier segments, final breakpoints)."""
    n = len(pts)
    if n < 2:
        return []
    bps = sorted(set(breakpoints))
    if not bps:
        bps = [0]

    def get_slice(b0: int, b1: int) -> FloatArray:
        if b1 > b0:
            return pts[b0 : b1 + 1]
        return np.vstack([pts[b0:], pts[: b1 + 1]])

    n_iter = max(1, max_iterations)
    ratio = max(1.0, stat_thresh_final / max(stat_thresh_initial, 1e-12))
    gamma = math.exp(math.log(ratio) / n_iter)
    thresh = stat_thresh_initial

    for _ in range(n_iter):
        # Merge adjacent segments if combined fit error increase < thresh
        changed = True
        while changed and len(bps) > (2 if is_closed else 2):
            changed = False
            m = len(bps)
            for i in range(m):
                if not is_closed and (i == 0 or i == m - 1):
                    continue
                b_mid = bps[i]
                if pinned_mask[b_mid]:
                    continue
                b_prev = bps[(i - 1) % m]
                b_next = bps[(i + 1) % m]
                if b_prev == b_next:
                    continue
                _, _, _, _, err_a = fit_data_fixed_ends(get_slice(b_prev, b_mid))
                _, _, _, _, err_b = fit_data_fixed_ends(get_slice(b_mid, b_next))
                _, _, _, _, err_ab = fit_data_fixed_ends(get_slice(b_prev, b_next))
                if err_ab - (err_a + err_b) <= thresh:
                    bps.pop(i)
                    changed = True
                    break

        # Swap (slide) non-pinned breakpoints +/-1 to lower total SSE
        m = len(bps)
        for i in range(m):
            if not is_closed and (i == 0 or i == m - 1):
                continue
            b_mid = bps[i]
            if pinned_mask[b_mid]:
                continue
            b_prev = bps[(i - 1) % m]
            b_next = bps[(i + 1) % m]
            _, _, _, _, err0 = fit_data_fixed_ends(get_slice(b_prev, b_mid))
            _, _, _, _, err1 = fit_data_fixed_ends(get_slice(b_mid, b_next))
            best_err = err0 + err1
            best_b = b_mid
            for delta in (-1, 1):
                cand = (b_mid + delta) % n
                if cand == b_prev or cand == b_next:
                    continue
                _, _, _, _, ca = fit_data_fixed_ends(get_slice(b_prev, cand))
                _, _, _, _, cb = fit_data_fixed_ends(get_slice(cand, b_next))
                if ca + cb < best_err - 1e-12:
                    best_err = ca + cb
                    best_b = cand
            bps[i] = best_b
        thresh = min(stat_thresh_final, thresh * gamma)

    segs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], bool]] = []
    m = len(bps)
    limit = m if is_closed else m - 1
    for i in range(limit):
        b0 = bps[i]
        b1 = bps[(i + 1) % m]
        p0, p1, p2, p3, _ = fit_data_fixed_ends(get_slice(b0, b1))
        segs.append((p0, p1, p2, p3, not pinned_mask[b1]))
    return segs, bps


def merge_and_swap_loop(
    pts: FloatArray,
    breakpoints: list[int],
    pinned_mask: list[bool],
    stat_thresh_initial: float,
    stat_thresh_final: float,
    max_iterations: int,
    is_closed: bool = True,
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], bool]]:
    """Run geometric stat_thresh DP merge/swap passes and return fitted Bezier segments."""
    segs, _ = merge_and_swap_with_bps(
        pts, breakpoints, pinned_mask, stat_thresh_initial, stat_thresh_final, max_iterations, is_closed=is_closed
    )
    return segs


def solve_mdl_dp(pts: FloatArray, stat_thresh: float = 0.2) -> list[Fragment]:
    """Compatibility helper returning Fragment list for a contour point array."""
    n = len(pts)
    if n < 2:
        return []
    bps = list(range(0, n, max(1, n // 4)))
    pinned = [False] * n
    pinned[0] = True
    segs = merge_and_swap_loop(pts, bps, pinned, 1e-8, stat_thresh, 10, is_closed=True)
    return [Fragment(start_offset=i, length=max(1, n // max(1, len(segs)))) for i in range(len(segs))]
