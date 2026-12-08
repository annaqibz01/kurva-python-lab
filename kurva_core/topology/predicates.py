"""Exact Shewchuk geometric predicates backed by the native Rust `kurva_robust` module."""

from __future__ import annotations

from kurva_core.fields.schema import SUBPIXEL_GRID_SCALE

try:
    import kurva_robust as _rust_robust
except ImportError as exc:  # pragma: no cover - surfaced clearly if extension is not built
    raise ImportError(
        "Native extension `kurva_robust` is not built. "
        "Run `maturin develop --release -m rust_robust/Cargo.toml`."
    ) from exc


def snap_coord(value: float, scale: int = SUBPIXEL_GRID_SCALE) -> float:
    """Snap a scalar coordinate onto the rational 1/scale fixed-point grid."""
    return int(round(value * scale)) / float(scale)


def snap_point(x: float, y: float, scale: int = SUBPIXEL_GRID_SCALE) -> tuple[float, float]:
    """Snap a 2D point onto the rational 1/scale fixed-point grid."""
    return snap_coord(x, scale), snap_coord(y, scale)


def orient2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> float:
    """Evaluate exact Shewchuk 2D orientation predicate via Rust `robust`."""
    return float(_rust_robust.orient2d(ax, ay, bx, by, cx, cy))


def incircle(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> float:
    """Evaluate exact Shewchuk 2D incircle predicate via Rust `robust`."""
    return float(_rust_robust.incircle(ax, ay, bx, by, cx, cy, dx, dy))


def polygon_signed_area(points: list[tuple[float, float]]) -> float:
    """Compute signed area of a closed polygon via shoelace sum (positive = CCW)."""
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def segments_properly_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Return True iff closed segments ab and cd cross at an interior point."""
    o1 = orient2d(a[0], a[1], b[0], b[1], c[0], c[1])
    o2 = orient2d(a[0], a[1], b[0], b[1], d[0], d[1])
    o3 = orient2d(c[0], c[1], d[0], d[1], a[0], a[1])
    o4 = orient2d(c[0], c[1], d[0], d[1], b[0], b[1])
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


__all__ = [
    "incircle",
    "orient2d",
    "polygon_signed_area",
    "segments_properly_intersect",
    "snap_coord",
    "snap_point",
]
