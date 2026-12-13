//! Analytical Shoelace polygon-pixel cell-clipping rasterizer with E_gen and vertex gradients.

use crate::clip_geom::{clip_axis, ClippedEdge};

pub fn clip_polygon_to_cell(
    poly_pts: &[(f64, f64)],
    cx: f64,
    cy: f64,
) -> (f64, Vec<(usize, f64, f64, f64)>) {
    let n = poly_pts.len();
    if n < 3 {
        return (0.0, Vec::new());
    }
    let mut edges: Vec<ClippedEdge> = Vec::with_capacity(n);
    for i in 0..n {
        let p0 = poly_pts[i];
        let p1 = poly_pts[(i + 1) % n];
        edges.push(ClippedEdge {
            x0: p0.0,
            y0: p0.1,
            x1: p1.0,
            y1: p1.1,
            orig_edge: i,
            s0: 0.0,
            s1: 1.0,
        });
    }
    let e1 = clip_axis(&edges, cx, true, true);
    let e2 = clip_axis(&e1, cx + 1.0, false, true);
    let e3 = clip_axis(&e2, cy, true, false);
    let e4 = clip_axis(&e3, cy + 1.0, false, false);
    if e4.is_empty() {
        return (0.0, Vec::new());
    }
    let mut area2 = 0.0;
    let mut grads = Vec::new();
    for e in &e4 {
        area2 += e.x0 * e.y1 - e.x1 * e.y0;
        if e.orig_edge != usize::MAX {
            let s_mid = 0.5 * (e.s0 + e.s1);
            grads.push((e.orig_edge, e.y1 - e.y0, -(e.x1 - e.x0), s_mid));
        }
    }
    let area = (0.5 * area2.abs()).clamp(0.0, 1.0);
    let sign = if area2 >= 0.0 { 1.0 } else { -1.0 };
    for g in &mut grads {
        g.1 *= sign;
        g.2 *= sign;
    }
    (area, grads)
}

fn poly_bbox(poly_pts: &[(f64, f64)], width: usize, height: usize) -> (usize, usize, usize, usize) {
    let min_x = poly_pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = poly_pts
        .iter()
        .map(|p| p.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = poly_pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = poly_pts
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let x0 = (min_x.floor() as isize).max(0) as usize;
    let x1 = (max_x.ceil() as isize).min(width as isize) as usize;
    let y0 = (min_y.floor() as isize).max(0) as usize;
    let y1 = (max_y.ceil() as isize).min(height as isize) as usize;
    (x0, x1, y0, y1)
}

pub fn rasterize_regions_shoelace(
    width: usize,
    height: usize,
    orig_rgba: &[f64],
    nodes_xy: &[(f64, f64)],
    region_loops: &[Vec<usize>],
    region_colors: &[[f64; 4]],
) -> (Vec<f64>, f64, Vec<(f64, f64)>) {
    let mut render = vec![0.0_f64; width * height * 4];
    let mut node_grad = vec![(0.0_f64, 0.0_f64); nodes_xy.len()];

    for (r_idx, loop_ids) in region_loops.iter().enumerate() {
        if loop_ids.len() < 3 {
            continue;
        }
        let color = region_colors[r_idx];
        let poly_pts: Vec<(f64, f64)> = loop_ids.iter().map(|&nid| nodes_xy[nid]).collect();
        let (x0, x1, y0, y1) = poly_bbox(&poly_pts, width, height);
        for py in y0..y1 {
            for px in x0..x1 {
                let (cov, _) = clip_polygon_to_cell(&poly_pts, px as f64, py as f64);
                if cov > 0.0 {
                    let base = (py * width + px) * 4;
                    for c in 0..4 {
                        render[base + c] += cov * color[c];
                    }
                }
            }
        }
    }

    let mut e_gen = 0.0;
    for i in 0..(width * height * 4) {
        let diff = render[i] - orig_rgba[i];
        e_gen += 0.5 * diff * diff;
    }

    for (r_idx, loop_ids) in region_loops.iter().enumerate() {
        let m = loop_ids.len();
        if m < 3 {
            continue;
        }
        let color = region_colors[r_idx];
        let poly_pts: Vec<(f64, f64)> = loop_ids.iter().map(|&nid| nodes_xy[nid]).collect();
        let (x0, x1, y0, y1) = poly_bbox(&poly_pts, width, height);
        for py in y0..y1 {
            for px in x0..x1 {
                let (cov, grads) = clip_polygon_to_cell(&poly_pts, px as f64, py as f64);
                if cov <= 0.0 || grads.is_empty() {
                    continue;
                }
                let base = (py * width + px) * 4;
                let d_cov = (render[base] - orig_rgba[base]) * color[0]
                    + (render[base + 1] - orig_rgba[base + 1]) * color[1]
                    + (render[base + 2] - orig_rgba[base + 2]) * color[2]
                    + (render[base + 3] - orig_rgba[base + 3]) * color[3];
                for (ei, nx, ny, s_mid) in grads {
                    let na = loop_ids[ei];
                    let nb = loop_ids[(ei + 1) % m];
                    let gx = 0.5 * d_cov * nx;
                    let gy = 0.5 * d_cov * ny;
                    node_grad[na].0 += (1.0 - s_mid) * gx;
                    node_grad[na].1 += (1.0 - s_mid) * gy;
                    node_grad[nb].0 += s_mid * gx;
                    node_grad[nb].1 += s_mid * gy;
                }
            }
        }
    }

    (render, e_gen, node_grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shoelace_cell_clip_areas() {
        let sq = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)];
        let (a_sq, _) = clip_polygon_to_cell(&sq, 0.0, 0.0);
        assert!((a_sq - 0.25).abs() < 1e-12);

        let tri = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];
        let (a_tri, _) = clip_polygon_to_cell(&tri, 0.0, 0.0);
        assert!((a_tri - 0.5).abs() < 1e-12);

        let big = [(-0.5, -0.5), (1.5, -0.5), (1.5, 1.5), (-0.5, 1.5)];
        let (a_big, _) = clip_polygon_to_cell(&big, 0.0, 0.0);
        assert!((a_big - 1.0).abs() < 1e-12);

        let sq_cw = [(0.25, 0.25), (0.25, 0.75), (0.75, 0.75), (0.75, 0.25)];
        let (a_cw, _) = clip_polygon_to_cell(&sq_cw, 0.0, 0.0);
        assert!((a_cw - 0.25).abs() < 1e-12);
    }
}
