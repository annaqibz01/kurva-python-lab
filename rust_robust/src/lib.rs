//! Exact Shewchuk geometric predicates (orient2d, incircle) exposed via PyO3.

use pyo3::prelude::*;
use robust::{incircle as robust_incircle, orient2d as robust_orient2d, Coord};

#[inline]
fn to_coord(x: f64, y: f64) -> Coord<f64> {
    Coord { x, y }
}

/// Exact adaptive 2D orientation predicate.
/// Returns > 0 if (a, b, c) is counter-clockwise, < 0 if clockwise, 0 if collinear.
#[pyfunction]
fn orient2d(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    robust_orient2d(to_coord(ax, ay), to_coord(bx, by), to_coord(cx, cy))
}

/// Exact adaptive 2D incircle predicate.
/// Returns > 0 if d lies inside the oriented circle (a, b, c), < 0 if outside, 0 if cocircular.
#[pyfunction]
fn incircle(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
    dx: f64,
    dy: f64,
) -> f64 {
    robust_incircle(
        to_coord(ax, ay),
        to_coord(bx, by),
        to_coord(cx, cy),
        to_coord(dx, dy),
    )
}

#[pymodule]
fn kurva_robust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(orient2d, m)?)?;
    m.add_function(wrap_pyfunction!(incircle, m)?)?;
    Ok(())
}
