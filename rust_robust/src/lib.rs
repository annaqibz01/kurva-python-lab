//! Exact geometric predicates, active-set simplex QP, and Shoelace cell-clipping rasterizer.

mod clip_geom;
mod shoelace_clip;
mod simplex_qp;

use pyo3::prelude::*;
use robust::{incircle as robust_incircle, orient2d as robust_orient2d, Coord};

#[inline]
fn to_coord(x: f64, y: f64) -> Coord<f64> {
    Coord { x, y }
}

/// Exact adaptive 2D orientation predicate.
#[pyfunction]
fn orient2d(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    robust_orient2d(to_coord(ax, ay), to_coord(bx, by), to_coord(cx, cy))
}

/// Exact adaptive 2D incircle predicate.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn incircle(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64, dx: f64, dy: f64) -> f64 {
    robust_incircle(
        to_coord(ax, ay),
        to_coord(bx, by),
        to_coord(cx, cy),
        to_coord(dx, dy),
    )
}

/// Solve simplex-constrained quadratic program for up to 9 neighbor colors.
#[pyfunction]
fn simplex_qp_solve(pixel: [f64; 4], colors: Vec<[f64; 4]>) -> Vec<f64> {
    let m = colors.len().min(9);
    let w = simplex_qp::solve_simplex_qp_slice(pixel, &colors[..m]);
    w[..m].to_vec()
}

/// Batch solve simplex QP across multiple pixels.
#[pyfunction]
fn simplex_qp_batch(pixels: Vec<[f64; 4]>, color_lists: Vec<Vec<[f64; 4]>>) -> Vec<Vec<f64>> {
    pixels
        .into_iter()
        .zip(color_lists)
        .map(|(p, cs)| {
            let m = cs.len().min(9);
            let w = simplex_qp::solve_simplex_qp_slice(p, &cs[..m]);
            w[..m].to_vec()
        })
        .collect()
}

/// Rasterize vector region polygons against [0, W] x [0, H] via Shoelace cell-clipping.
/// Returns (rendered_rgba_flat, e_gen, node_gradients_xy).
#[pyfunction]
fn rasterize_shoelace_e_gen(
    width: usize,
    height: usize,
    orig_rgba_flat: Vec<f64>,
    nodes_xy: Vec<(f64, f64)>,
    region_loops: Vec<Vec<usize>>,
    region_colors: Vec<[f64; 4]>,
) -> (Vec<f64>, f64, Vec<(f64, f64)>) {
    shoelace_clip::rasterize_regions_shoelace(
        width,
        height,
        &orig_rgba_flat,
        &nodes_xy,
        &region_loops,
        &region_colors,
    )
}

#[pymodule]
fn kurva_robust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(orient2d, m)?)?;
    m.add_function(wrap_pyfunction!(incircle, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_qp_solve, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_qp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_shoelace_e_gen, m)?)?;
    Ok(())
}
