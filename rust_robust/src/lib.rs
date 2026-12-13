//! Exact geometric predicates, active-set simplex QP, and Shoelace cell-clipping rasterizer.

mod clip_geom;
mod dirty_render;
mod gen_model;
mod prior_eval;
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

/// Run Polak-Ribiere CG phase with AngularPrior, AirPressure, and hole-aware GenerativeModel.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_cg_phase_rust(
    width: usize,
    height: usize,
    orig_rgba_flat: Vec<f64>,
    coords: Vec<(f64, f64)>,
    init_coords: Vec<(f64, f64)>,
    locked: Vec<bool>,
    region_loops: Vec<Vec<usize>>,
    region_colors: Vec<[f64; 4]>,
    region_parents: Vec<isize>,
    region_pixel_counts: Vec<usize>,
    region_punctured: Vec<Vec<bool>>,
    meas_type: i32,
    w_prior: f64,
    w_len_pen: f64,
    w_air: f64,
    anti_inv_meas: f64,
    anti_inv_prior: f64,
    cg_restart: usize,
    cg_max_iter: usize,
    cg_min_iter: usize,
    cg_step_frac: f64,
    cg_max_step: f64,
    cg_rel_tol: f64,
    cg_abs_tol: f64,
) -> Vec<(f64, f64)> {
    gen_model::run_cg_phase_native(
        width,
        height,
        &orig_rgba_flat,
        &coords,
        &init_coords,
        &locked,
        &region_loops,
        &region_colors,
        &region_parents,
        &region_pixel_counts,
        &region_punctured,
        meas_type,
        w_prior,
        w_len_pen,
        w_air,
        anti_inv_meas,
        anti_inv_prior,
        cg_restart,
        cg_max_iter,
        cg_min_iter,
        cg_step_frac,
        cg_max_step,
        cg_rel_tol,
        cg_abs_tol,
    )
}

#[pymodule]
fn kurva_robust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(orient2d, m)?)?;
    m.add_function(wrap_pyfunction!(incircle, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_qp_solve, m)?)?;
    m.add_function(wrap_pyfunction!(simplex_qp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_shoelace_e_gen, m)?)?;
    m.add_function(wrap_pyfunction!(run_cg_phase_rust, m)?)?;
    Ok(())
}
