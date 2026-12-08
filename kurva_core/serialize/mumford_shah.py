"""Stage 4: 1D Mumford-Shah dynamic programming for optimal gradient color stops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class GradientStop:
    """Single color stop in an SVG linear or radial gradient."""

    offset: float  # [0.0, 1.0]
    color_oklab: tuple[float, float, float]
    opacity: float = 1.0


def mumford_shah_1d_stops(
    u: np.ndarray,
    colors: np.ndarray,
    max_bins: int = 256,
    lambda_ms: float = 0.0004,
) -> tuple[list[GradientStop], np.ndarray]:
    """Partition 1D projected color profile via O(M^2) Mumford-Shah DP (M <= 256)."""
    m = min(max_bins, max(16, int(u.shape[0] // 6)))
    edges = np.linspace(0.0, 1.0, m + 1)
    bin_idx = np.clip((u * m).astype(np.int32), 0, m - 1)

    counts = np.bincount(bin_idx, minlength=m).astype(np.float64)
    sums = np.zeros((m, 3), dtype=np.float64)
    for c in range(3):
        sums[:, c] = np.bincount(bin_idx, weights=colors[:, c], minlength=m)

    valid = counts > 0
    if np.sum(valid) < 2:
        med = tuple(float(x) for x in np.median(colors, axis=0))
        c3 = (med[0], med[1], med[2])
        pred = np.broadcast_to(np.asarray(c3)[None, :], colors.shape).copy()
        return [GradientStop(0.0, c3), GradientStop(1.0, c3)], pred

    xs_m = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros((m, 3), dtype=np.float64)
    for c in range(3):
        prof[:, c] = np.interp(xs_m, xs_m[valid], sums[valid, c] / counts[valid])

    w_eff = np.maximum(counts, 1e-3)
    p_w = np.concatenate([[0.0], np.cumsum(w_eff)])
    p_wu = np.concatenate([[0.0], np.cumsum(w_eff * xs_m)])
    p_wu2 = np.concatenate([[0.0], np.cumsum(w_eff * xs_m * xs_m)])
    p_wc = np.vstack([np.zeros((1, 3)), np.cumsum(w_eff[:, None] * prof, axis=0)])
    p_wuc = np.vstack([np.zeros((1, 3)), np.cumsum((w_eff * xs_m)[:, None] * prof, axis=0)])
    p_wc2 = np.concatenate([[0.0], np.cumsum(w_eff * np.sum(prof * prof, axis=1))])

    def _seg_cost(i: int, j: int) -> float:
        sw = p_w[j] - p_w[i]
        if sw <= 1e-6:
            return 0.0
        su = p_wu[j] - p_wu[i]
        su2 = p_wu2[j] - p_wu2[i]
        sc = p_wc[j] - p_wc[i]
        suc = p_wuc[j] - p_wuc[i]
        sc2 = p_wc2[j] - p_wc2[i]
        denom = sw * su2 - su * su
        if denom < 1e-9:
            mean_c = sc / sw
            return float(max(0.0, sc2 - sw * float(np.sum(mean_c * mean_c))))
        slope = (sw * suc - su * sc) / denom
        inter = (sc - slope * su) / sw
        err = sc2 - np.sum(inter * sc + slope * suc)
        return float(max(0.0, err))

    dp = np.full(m + 1, float("inf"), dtype=np.float64)
    prev = np.zeros(m + 1, dtype=np.int32)
    dp[0] = 0.0
    pen = lambda_ms * float(np.sum(w_eff))
    stride = max(1, m // 32)
    for j in range(1, m + 1):
        for i in range(0, j, stride):
            cost = dp[i] + _seg_cost(i, j) + pen
            if cost < dp[j]:
                dp[j] = cost
                prev[j] = i
        cost1 = dp[j - 1] + _seg_cost(j - 1, j) + pen
        if cost1 < dp[j]:
            dp[j] = cost1
            prev[j] = j - 1

    knots: list[int] = [m]
    cur = m
    while cur > 0:
        cur = int(prev[cur])
        knots.append(cur)
    knots = sorted(set(knots))
    if len(knots) == 2 and float(np.linalg.norm(prof[0] - prof[m - 1])) > 0.05:
        knots = sorted({int(round(i * m / 16.0)) for i in range(17)})
    elif len(knots) > 9:
        knots = [knots[0], knots[len(knots) // 3], knots[(2 * len(knots)) // 3], knots[-1]]

    stops: list[GradientStop] = []
    for k in knots:
        idx = min(m - 1, max(0, k if k < m else m - 1))
        col = tuple(float(v) for v in prof[idx])
        stops.append(GradientStop(offset=float(k) / float(m), color_oklab=(col[0], col[1], col[2])))

    offs = np.array([s.offset for s in stops], dtype=np.float64)
    cols_s = np.array([s.color_oklab for s in stops], dtype=np.float64)
    pred = np.zeros_like(colors)
    for c in range(3):
        pred[:, c] = np.interp(u, offs, cols_s[:, c])
    return stops, pred


__all__ = ["GradientStop", "mumford_shah_1d_stops"]
