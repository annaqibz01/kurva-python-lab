"""Raph Levien's (kurbo) O(1) Green's theorem prefix sums and quartic G1 cubic solver."""

from __future__ import annotations

import math

import numpy as np


class CurveMomentsPrefix:
    """O(1) query structure for Green's theorem signed area and first moments."""

    def __init__(self, pts: np.ndarray) -> None:
        self.pts = np.asarray(pts, dtype=np.float64)
        n = self.pts.shape[0]
        self.area_pref = np.zeros(n, dtype=np.float64)
        self.mx_pref = np.zeros(n, dtype=np.float64)
        self.my_pref = np.zeros(n, dtype=np.float64)
        self.len_pref = np.zeros(n, dtype=np.float64)
        if n < 2:
            return
        dx = np.diff(self.pts[:, 0])
        dy = np.diff(self.pts[:, 1])
        x0, x1 = self.pts[:-1, 0], self.pts[1:, 0]
        y0, y1 = self.pts[:-1, 1], self.pts[1:, 1]
        da = 0.5 * (x0 * y1 - x1 * y0)
        dmx = (x0 * y1 - x1 * y0) * (x0 + x1) / 6.0
        dmy = (x0 * y1 - x1 * y0) * (y0 + y1) / 6.0
        ds = np.hypot(dx, dy)
        self.area_pref[1:] = np.cumsum(da)
        self.mx_pref[1:] = np.cumsum(dmx)
        self.my_pref[1:] = np.cumsum(dmy)
        self.len_pref[1:] = np.cumsum(ds)

    def segment_area(self, i: int, j: int) -> float:
        """Signed chord-relative area between polyline points i and j in O(1)."""
        p0 = self.pts[i]
        p1 = self.pts[j]
        open_area = float(self.area_pref[j] - self.area_pref[i])
        chord_close = 0.5 * (p1[0] * p0[1] - p0[0] * p1[1])
        return open_area + chord_close

    def segment_length(self, i: int, j: int) -> float:
        """Arc length along polyline from index i to j in O(1)."""
        return float(self.len_pref[j] - self.len_pref[i])


def cubic_signed_area(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Exact Green's theorem signed area between cubic Bezier and chord p0->p3."""
    d1 = p1 - p0
    d2 = p2 - p0
    d3 = p3 - p0
    cross12 = float(d1[0] * d2[1] - d1[1] * d2[0])
    cross13 = float(d1[0] * d3[1] - d1[1] * d3[0])
    cross23 = float(d2[0] * d3[1] - d2[1] * d3[0])
    return (3.0 * cross12 + 3.0 * cross13 + 6.0 * cross23) / 20.0


def fit_g1_cubic_quartic(
    pts: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    target_area: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit G1-constrained CubicBezier control arms matching chord area and midpoint."""
    p0 = np.asarray(pts[0], dtype=np.float64)
    p3 = np.asarray(pts[-1], dtype=np.float64)
    chord = p3 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-6 or pts.shape[0] < 3:
        return p0, p0 + chord / 3.0, p0 + 2.0 * chord / 3.0, p3

    t0_u = t0 / max(float(np.linalg.norm(t0)), 1e-8)
    t1_u = t1 / max(float(np.linalg.norm(t1)), 1e-8)

    if target_area is None:
        x0, y0 = pts[:-1, 0], pts[:-1, 1]
        x1, y1 = pts[1:, 0], pts[1:, 1]
        poly_area = 0.5 * float(np.sum(x0 * y1 - x1 * y0))
        target_area = poly_area + 0.5 * float(p3[0] * p0[1] - p0[0] * p3[1])

    # Midpoint B(0.5) = 0.5*(p0 + p3) + (3/8)*(a*t0_u - b*t1_u)
    mid_obs = pts[pts.shape[0] // 2]
    rhs_mid = (8.0 / 3.0) * (mid_obs - 0.5 * (p0 + p3))
    mat = np.column_stack([t0_u, -t1_u])
    det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
    if abs(det) > 1e-4:
        ab = np.linalg.solve(mat, rhs_mid)
        a_len = float(np.clip(ab[0], 0.05 * chord_len, 1.2 * chord_len))
        b_len = float(np.clip(ab[1], 0.05 * chord_len, 1.2 * chord_len))
    else:
        a_len = chord_len / 3.0
        b_len = chord_len / 3.0

    # Refine arm scale s so cubic signed area matches target_area
    # d1 = s*a*t0, d2 = chord - s*b*t1, d3 = chord
    c13 = float(t0_u[0] * chord[1] - t0_u[1] * chord[0])
    c23_arm = float((-t1_u[0]) * chord[1] - (-t1_u[1]) * chord[0])
    c12_arm = float(t0_u[0] * (-t1_u[1]) - t0_u[1] * (-t1_u[0]))
    lin_coeff = 0.30 * (a_len * c13 + b_len * c23_arm)
    quad_coeff = 0.15 * (a_len * b_len * c12_arm)

    if abs(quad_coeff) > 1e-8 or abs(lin_coeff) > 1e-8:
        disc = lin_coeff * lin_coeff + 4.0 * quad_coeff * target_area
        if disc >= 0.0 and abs(quad_coeff) > 1e-8:
            s1 = (-lin_coeff + math.sqrt(disc)) / (2.0 * quad_coeff)
            s2 = (-lin_coeff - math.sqrt(disc)) / (2.0 * quad_coeff)
            s = s1 if abs(s1 - 1.0) <= abs(s2 - 1.0) else s2
        elif abs(lin_coeff) > 1e-8:
            s = target_area / lin_coeff
        else:
            s = 1.0
        s = float(np.clip(s, 0.25, 2.0))
        a_len *= s
        b_len *= s

    p1 = p0 + a_len * t0_u
    p2 = p3 - b_len * t1_u
    return p0, p1, p2, p3


def arc_to_cubic_goldapp(
    center: tuple[float, float],
    radius: float,
    theta0: float,
    theta1: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Convert circular arc (|dtheta| <= pi/2) to cubic Bezier via Goldapp constant."""
    dtheta = theta1 - theta0
    k = (4.0 / 3.0) * math.tan(0.25 * dtheta)
    c0, s0 = math.cos(theta0), math.sin(theta0)
    c1, s1 = math.cos(theta1), math.sin(theta1)
    cx, cy = center
    p0 = (cx + radius * c0, cy + radius * s0)
    p3 = (cx + radius * c1, cy + radius * s1)
    p1 = (p0[0] - k * radius * s0, p0[1] + k * radius * c0)
    p2 = (p3[0] + k * radius * s1, p3[1] - k * radius * c1)
    return p0, p1, p2, p3


__all__ = [
    "CurveMomentsPrefix",
    "arc_to_cubic_goldapp",
    "cubic_signed_area",
    "fit_g1_cubic_quartic",
]
