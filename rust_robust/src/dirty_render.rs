//! Dirty-bounding-box hole-aware Shoelace cell-clipping renderer.

use crate::shoelace_clip::clip_polygon_to_cell;

#[inline]
fn poly_bbox_clamped(pts: &[[f64; 2]], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in pts {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    (
        (min_x.floor() as isize).max(0) as usize,
        (max_x.ceil() as isize).min(w as isize).max(0) as usize,
        (min_y.floor() as isize).max(0) as usize,
        (max_y.ceil() as isize).min(h as isize).max(0) as usize,
    )
}

#[inline]
fn any_edge_near_cell(pts: &[[f64; 2]], cx: f64, cy: f64) -> bool {
    let m = pts.len();
    for i in 0..m {
        let (a, b) = (pts[i], pts[(i + 1) % m]);
        if a[0].max(b[0]) >= cx
            && a[0].min(b[0]) <= cx + 1.0
            && a[1].max(b[1]) >= cy
            && a[1].min(b[1]) <= cy + 1.0
        {
            return true;
        }
    }
    false
}

#[inline]
fn point_in_poly_center(pts: &[[f64; 2]], px: f64, py: f64) -> bool {
    let (mut inside, m) = (false, pts.len());
    for i in 0..m {
        let (a, b) = (pts[i], pts[(i + 1) % m]);
        if (a[1] > py) != (b[1] > py) && px < a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            inside = !inside;
        }
    }
    inside
}

pub struct DirtyRenderer<'a> {
    w: usize,
    h: usize,
    orig: &'a [f64],
    loops: &'a [Vec<usize>],
    eff_colors: Vec<[f64; 4]>,
    reg_cov: Vec<Vec<f64>>,
    render: Vec<f64>,
    last_coords: Vec<[f64; 2]>,
    initialized: bool,
}

impl<'a> DirtyRenderer<'a> {
    pub fn new(
        w: usize,
        h: usize,
        orig: &'a [f64],
        loops: &'a [Vec<usize>],
        colors: &[[f64; 4]],
        parents: &[isize],
        n_nodes: usize,
    ) -> Self {
        let eff_colors = colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let p = parents.get(i).copied().unwrap_or(-1);
                if p >= 0 && (p as usize) < colors.len() {
                    let pc = colors[p as usize];
                    [c[0] - pc[0], c[1] - pc[1], c[2] - pc[2], c[3] - pc[3]]
                } else {
                    *c
                }
            })
            .collect();
        Self {
            w,
            h,
            orig,
            loops,
            eff_colors,
            reg_cov: vec![vec![0.0; w * h]; loops.len()],
            render: vec![0.0; w * h * 4],
            last_coords: vec![[0.0, 0.0]; n_nodes],
            initialized: false,
        }
    }

    pub fn eval_egen_and_grad(&mut self, coords: &[[f64; 2]]) -> (f64, Vec<[f64; 2]>) {
        let (mut pts_buf, mut pts_arr) = (Vec::new(), Vec::new());
        for (r_idx, lp) in self.loops.iter().enumerate() {
            if lp.len() < 3 {
                continue;
            }
            let ec = self.eff_colors[r_idx];
            let moved = !self.initialized
                || lp.iter().any(|&nid| {
                    (coords[nid][0] - self.last_coords[nid][0]).abs() > 1e-12
                        || (coords[nid][1] - self.last_coords[nid][1]).abs() > 1e-12
                });
            if !moved {
                continue;
            }
            pts_arr.clear();
            pts_buf.clear();
            for &nid in lp {
                pts_arr.push(coords[nid]);
                pts_buf.push((coords[nid][0], coords[nid][1]));
            }
            let (x0, x1, y0, y1) = if !self.initialized {
                poly_bbox_clamped(&pts_arr, self.w, self.h)
            } else {
                let (mut bx0, mut bx1, mut by0, mut by1) = (self.w, 0usize, self.h, 0usize);
                for (k, &nid) in lp.iter().enumerate() {
                    let d = (coords[nid][0] - self.last_coords[nid][0]).abs()
                        + (coords[nid][1] - self.last_coords[nid][1]).abs();
                    if d > 1e-12 {
                        let m = lp.len();
                        for &id in &[nid, lp[(k + 1) % m], lp[(k + m - 1) % m]] {
                            for p in &[coords[id], self.last_coords[id]] {
                                bx0 = bx0.min((p[0].floor() as isize - 1).max(0) as usize);
                                bx1 = bx1
                                    .max((p[0].ceil() as isize + 1).min(self.w as isize).max(0)
                                        as usize);
                                by0 = by0.min((p[1].floor() as isize - 1).max(0) as usize);
                                by1 = by1
                                    .max((p[1].ceil() as isize + 1).min(self.h as isize).max(0)
                                        as usize);
                            }
                        }
                    }
                }
                (bx0, bx1, by0, by1)
            };
            let cov_buf = &mut self.reg_cov[r_idx];
            for py in y0..y1 {
                for px in x0..x1 {
                    let cov = if any_edge_near_cell(&pts_arr, px as f64, py as f64) {
                        clip_polygon_to_cell(&pts_buf, px as f64, py as f64).0
                    } else if point_in_poly_center(&pts_arr, px as f64 + 0.5, py as f64 + 0.5) {
                        1.0
                    } else {
                        0.0
                    };
                    let idx = py * self.w + px;
                    let dc = cov - cov_buf[idx];
                    if dc.abs() > 0.0 {
                        cov_buf[idx] = cov;
                        let base = idx * 4;
                        for (c, &ec_v) in ec.iter().enumerate() {
                            self.render[base + c] += dc * ec_v;
                        }
                    }
                }
            }
        }
        self.last_coords.copy_from_slice(coords);
        self.initialized = true;

        let e_gen: f64 = (0..(self.w * self.h * 4))
            .map(|i| {
                let d = self.render[i] - self.orig[i];
                0.5 * d * d
            })
            .sum();
        let mut n_grad = vec![[0.0_f64; 2]; coords.len()];
        for (r_idx, lp) in self.loops.iter().enumerate() {
            let m = lp.len();
            if m < 3 {
                continue;
            }
            let ec = self.eff_colors[r_idx];
            pts_arr.clear();
            pts_buf.clear();
            for &nid in lp {
                pts_arr.push(coords[nid]);
                pts_buf.push((coords[nid][0], coords[nid][1]));
            }
            let (x0, x1, y0, y1) = poly_bbox_clamped(&pts_arr, self.w, self.h);
            for py in y0..y1 {
                for px in x0..x1 {
                    if !any_edge_near_cell(&pts_arr, px as f64, py as f64) {
                        continue;
                    }
                    let (cov, grads) = clip_polygon_to_cell(&pts_buf, px as f64, py as f64);
                    if cov <= 0.0 || grads.is_empty() {
                        continue;
                    }
                    let base = (py * self.w + px) * 4;
                    let d_cov = (0..4)
                        .map(|c| (self.render[base + c] - self.orig[base + c]) * ec[c])
                        .sum::<f64>();
                    for (ei, nx, ny, s_mid) in grads {
                        let (na, nb) = (lp[ei], lp[(ei + 1) % m]);
                        let (gx, gy) = (d_cov * nx, d_cov * ny);
                        n_grad[na][0] += (1.0 - s_mid) * gx;
                        n_grad[na][1] += (1.0 - s_mid) * gy;
                        n_grad[nb][0] += s_mid * gx;
                        n_grad[nb][1] += s_mid * gy;
                    }
                }
            }
        }
        (e_gen, n_grad)
    }
}
