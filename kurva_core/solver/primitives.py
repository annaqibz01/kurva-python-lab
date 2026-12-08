"""Geometric curve and whole-shape primitives with Taubin + Ahn ODF fitting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True, slots=True)
class LineSegment:
    p0: tuple[float, float]
    p1: tuple[float, float]
    bits: float = 32.0


@dataclass(frozen=True, slots=True)
class CircularArc:
    center: tuple[float, float]
    radius: float
    theta0: float
    theta1: float
    p0: tuple[float, float]
    p1: tuple[float, float]
    bits: float = 48.0


@dataclass(frozen=True, slots=True)
class EllipticalArc:
    center: tuple[float, float]
    rx: float
    ry: float
    angle: float
    theta0: float
    theta1: float
    p0: tuple[float, float]
    p1: tuple[float, float]
    bits: float = 64.0


@dataclass(frozen=True, slots=True)
class CubicBezier:
    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    p3: tuple[float, float]
    bits: float = 64.0


@dataclass(frozen=True, slots=True)
class CirclePrimitive:
    center: tuple[float, float]
    radius: float
    bits: float = 48.0


@dataclass(frozen=True, slots=True)
class EllipsePrimitive:
    center: tuple[float, float]
    rx: float
    ry: float
    angle: float
    bits: float = 80.0


@dataclass(frozen=True, slots=True)
class RoundedRectPrimitive:
    x: float
    y: float
    width: float
    height: float
    rx: float
    ry: float
    bits: float = 80.0


Primitive = (
    LineSegment
    | CircularArc
    | EllipticalArc
    | CubicBezier
    | CirclePrimitive
    | EllipsePrimitive
    | RoundedRectPrimitive
)


def fit_circle_taubin_fast(pts: np.ndarray) -> tuple[float, float, float]:
    """Closed-form algebraic Taubin circle fit (cx, cy, r) without iterative ODF."""
    p = np.asarray(pts, dtype=np.float64)
    mean = np.mean(p, axis=0)
    u = p - mean
    z = np.sum(u * u, axis=1)
    design = np.column_stack([u[:, 0], u[:, 1], np.ones(p.shape[0], dtype=np.float64)])
    cov = design.T @ design
    if abs(np.linalg.det(cov)) < 1e-10:
        r0 = float(np.mean(np.sqrt(z)))
        return float(mean[0]), float(mean[1]), max(r0, 1e-3)
    sol = np.linalg.lstsq(design, -z, rcond=None)[0]
    cx0 = float(mean[0] - 0.5 * sol[0])
    cy0 = float(mean[1] - 0.5 * sol[1])
    r0 = float(math.sqrt(max(0.25 * (sol[0] ** 2 + sol[1] ** 2) - sol[2], 1e-6)))
    return cx0, cy0, r0


def fit_circle_taubin_odf(pts: np.ndarray) -> tuple[float, float, float]:
    """Fit circle (cx, cy, r) via algebraic Taubin init + Ahn ODF refinement."""
    p = np.asarray(pts, dtype=np.float64)
    cx0, cy0, r0 = fit_circle_taubin_fast(p)
    res = least_squares(
        lambda v: np.hypot(p[:, 0] - v[0], p[:, 1] - v[1]) - abs(v[2]),
        x0=np.array([cx0, cy0, r0], dtype=np.float64),
        max_nfev=15,
    )
    return float(res.x[0]), float(res.x[1]), float(abs(res.x[2]))


def fit_ellipse_odf(pts: np.ndarray) -> tuple[float, float, float, float, float]:
    """Fit ellipse (cx, cy, rx, ry, angle) via PCA init + Ahn ODF refinement."""
    p = np.asarray(pts, dtype=np.float64)
    center = np.mean(p, axis=0)
    u = p - center
    cov = np.cov(u.T) if p.shape[0] > 2 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-4)
    eigvecs = eigvecs[:, order]
    rx0 = float(math.sqrt(2.0 * eigvals[0]))
    ry0 = float(math.sqrt(2.0 * eigvals[1]))
    ang0 = float(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))

    def _res(v: np.ndarray) -> np.ndarray:
        cx, cy, rx, ry, ang = v
        rx, ry = max(abs(rx), 1e-3), max(abs(ry), 1e-3)
        ca, sa = math.cos(ang), math.sin(ang)
        dx = p[:, 0] - cx
        dy = p[:, 1] - cy
        lx = ca * dx + sa * dy
        ly = -sa * dx + ca * dy
        # Sampsons / first-order orthogonal distance approximation to ellipse
        f = (lx / rx) ** 2 + (ly / ry) ** 2 - 1.0
        grad_n = 2.0 * np.hypot(lx / (rx * rx), ly / (ry * ry))
        return f / np.maximum(grad_n, 1e-6)

    sol = least_squares(_res, x0=np.array([center[0], center[1], rx0, ry0, ang0]), max_nfev=15)
    cx, cy, rx, ry, ang = sol.x
    return float(cx), float(cy), float(abs(rx)), float(abs(ry)), float(ang)


def fit_rounded_rect(pts: np.ndarray) -> RoundedRectPrimitive:
    """Fit an axis-aligned RoundedRectPrimitive from closed boundary points."""
    p = np.asarray(pts, dtype=np.float64)
    xmin, ymin = np.min(p, axis=0)
    xmax, ymax = np.max(p, axis=0)
    w = max(float(xmax - xmin), 1e-3)
    h = max(float(ymax - ymin), 1e-3)
    # Estimate corner radius from points near corners
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    dx = np.abs(p[:, 0] - cx) - 0.5 * w
    dy = np.abs(p[:, 1] - cy) - 0.5 * h
    in_corner = (dx > -0.25 * min(w, h)) & (dy > -0.25 * min(w, h))
    if np.any(in_corner):
        # Distance from corner vertex gives approx (2 - sqrt(2)) * r
        diag_gap = np.min(np.hypot(dx[in_corner], dy[in_corner]))
        r = float(np.clip(diag_gap / max(math.sqrt(2.0) - 1.0, 0.414), 0.0, 0.45 * min(w, h)))
    else:
        r = 0.0
    if r < 0.5:
        r = 0.0
    return RoundedRectPrimitive(x=float(xmin), y=float(ymin), width=w, height=h, rx=r, ry=r)


def _rounded_rect_sdf(pts: np.ndarray, rect: RoundedRectPrimitive) -> np.ndarray:
    """Exact 2D signed distance to a rounded rectangle."""
    cx = rect.x + 0.5 * rect.width
    cy = rect.y + 0.5 * rect.height
    hx = max(0.5 * rect.width - rect.rx, 1e-6)
    hy = max(0.5 * rect.height - rect.ry, 1e-6)
    qx = np.abs(pts[:, 0] - cx) - hx
    qy = np.abs(pts[:, 1] - cy) - hy
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return out + inside - rect.rx


def primitive_perp_residuals(prim: Primitive, pts: np.ndarray) -> np.ndarray:
    """Return unsigned orthogonal distance from each point in `pts` to `prim`."""
    p = np.asarray(pts, dtype=np.float64)
    if isinstance(prim, LineSegment):
        a = np.array(prim.p0, dtype=np.float64)
        b = np.array(prim.p1, dtype=np.float64)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-10:
            return np.linalg.norm(p - a, axis=1)
        t = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab[None, :]
        return np.linalg.norm(p - proj, axis=1)
    if isinstance(prim, (CircularArc, CirclePrimitive)):
        cx, cy = prim.center
        return np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - prim.radius)
    if isinstance(prim, (EllipticalArc, EllipsePrimitive)):
        cx, cy = prim.center
        ca, sa = math.cos(prim.angle), math.sin(prim.angle)
        dx, dy = p[:, 0] - cx, p[:, 1] - cy
        lx, ly = ca * dx + sa * dy, -sa * dx + ca * dy
        rx, ry = max(prim.rx, 1e-3), max(prim.ry, 1e-3)
        f = (lx / rx) ** 2 + (ly / ry) ** 2 - 1.0
        grad_n = 2.0 * np.hypot(lx / (rx * rx), ly / (ry * ry))
        return np.abs(f) / np.maximum(grad_n, 1e-6)
    if isinstance(prim, RoundedRectPrimitive):
        return np.abs(_rounded_rect_sdf(p, prim))
    if isinstance(prim, CubicBezier):
        ts = np.linspace(0.0, 1.0, 17, dtype=np.float64)[:, None]
        omt = 1.0 - ts
        c = (
            (omt**3) * np.array(prim.p0)
            + 3.0 * (omt**2) * ts * np.array(prim.p1)
            + 3.0 * omt * (ts**2) * np.array(prim.p2)
            + (ts**3) * np.array(prim.p3)
        )
        dists = np.linalg.norm(p[:, None, :] - c[None, :, :], axis=2)
        return np.min(dists, axis=1)
    raise TypeError(f"Unsupported primitive type: {type(prim).__name__}")


__all__ = [
    "CirclePrimitive",
    "CircularArc",
    "CubicBezier",
    "EllipsePrimitive",
    "EllipticalArc",
    "LineSegment",
    "Primitive",
    "RoundedRectPrimitive",
    "fit_circle_taubin_fast",
    "fit_circle_taubin_odf",
    "fit_ellipse_odf",
    "fit_rounded_rect",
    "primitive_perp_residuals",
]
