//! Fast Rust Polak-Ribiere CG + hole-aware dirty-bbox Shoelace GenerativeModel.

use crate::dirty_render::DirtyRenderer;
use crate::prior_eval::eval_prior_and_inv;

#[allow(clippy::too_many_arguments)]
pub fn run_cg_phase_native(
    w: usize,
    h: usize,
    orig: &[f64],
    coords_in: &[(f64, f64)],
    init_in: &[(f64, f64)],
    locked: &[bool],
    loops: &[Vec<usize>],
    colors: &[[f64; 4]],
    parents: &[isize],
    pixel_counts: &[usize],
    punctured: &[Vec<bool>],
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
    let mut coords: Vec<[f64; 2]> = coords_in.iter().map(|&(x, y)| [x, y]).collect();
    let init_c: Vec<[f64; 2]> = init_in.iter().map(|&(x, y)| [x, y]).collect();
    let mut renderer = DirtyRenderer::new(w, h, orig, loops, colors, parents, coords.len());
    let mut eval = |c: &[[f64; 2]]| -> (f64, Vec<[f64; 2]>) {
        let (mut ep, mut gp, inv) = eval_prior_and_inv(
            c,
            &init_c,
            loops,
            pixel_counts,
            punctured,
            w_prior,
            w_len_pen,
            w_air,
        );
        let (mut em, mut gm) = if meas_type == 1 && !orig.is_empty() && !loops.is_empty() {
            renderer.eval_egen_and_grad(c)
        } else {
            let (mut e, mut g) = (0.0, vec![[0.0; 2]; c.len()]);
            for i in 0..c.len() {
                let (dx, dy) = (c[i][0] - init_c[i][0], c[i][1] - init_c[i][1]);
                if meas_type == 2 {
                    let dist = dx.hypot(dy);
                    let ex = (dist - 0.7).max(0.0);
                    e += ex * ex;
                    let sc = if dist > 1e-9 { 2.0 * ex / dist } else { 0.0 };
                    g[i] = [dx * sc, dy * sc];
                } else {
                    e += dx * dx + dy * dy;
                    g[i] = [2.0 * dx, 2.0 * dy];
                }
            }
            (e, g)
        };
        if inv {
            em *= anti_inv_meas;
            ep *= anti_inv_prior;
            for i in 0..c.len() {
                gm[i] = [gm[i][0] * anti_inv_meas, gm[i][1] * anti_inv_meas];
                gp[i] = [gp[i][0] * anti_inv_prior, gp[i][1] * anti_inv_prior];
            }
        }
        let tot = (0..c.len())
            .map(|i| {
                if locked.get(i).copied().unwrap_or(false) {
                    [0.0, 0.0]
                } else {
                    [gp[i][0] + gm[i][0], gp[i][1] + gm[i][1]]
                }
            })
            .collect();
        (ep + em, tot)
    };
    let (mut f_val, mut g) = eval(&coords);
    let mut d: Vec<[f64; 2]> = g.iter().map(|v| [-v[0], -v[1]]).collect();
    let mut g_prev = g.clone();
    for it in 0..cg_max_iter {
        let g_norm = g
            .iter()
            .map(|v| v[0] * v[0] + v[1] * v[1])
            .sum::<f64>()
            .sqrt();
        if it >= cg_min_iter && g_norm <= cg_abs_tol {
            break;
        }
        let max_d = d.iter().map(|v| v[0].hypot(v[1])).fold(0.0_f64, f64::max);
        let sc = if max_d > cg_max_step && max_d > 0.0 {
            cg_max_step / max_d
        } else {
            1.0
        };
        let (mut alpha, mut accepted) = (cg_step_frac, false);
        for _ in 0..6 {
            let cand: Vec<[f64; 2]> = coords
                .iter()
                .zip(&d)
                .map(|(c, dv)| {
                    [
                        (c[0] + alpha * sc * dv[0]).clamp(0.0, w as f64),
                        (c[1] + alpha * sc * dv[1]).clamp(0.0, h as f64),
                    ]
                })
                .collect();
            let (fnw, gnw) = eval(&cand);
            if fnw <= f_val {
                let rel = (f_val - fnw).abs() / f_val.abs().max(1.0);
                coords = cand;
                f_val = fnw;
                g = gnw;
                accepted = true;
                if it >= cg_min_iter && rel < cg_rel_tol {
                    return coords.into_iter().map(|p| (p[0], p[1])).collect();
                }
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            d = g.iter().map(|v| [-v[0], -v[1]]).collect();
            continue;
        }
        let beta = if (it + 1) % cg_restart.max(1) == 0 {
            0.0
        } else {
            let den = g_prev
                .iter()
                .map(|v| v[0] * v[0] + v[1] * v[1])
                .sum::<f64>()
                .max(1e-12);
            (g.iter()
                .zip(&g_prev)
                .map(|(a, b)| a[0] * (a[0] - b[0]) + a[1] * (a[1] - b[1]))
                .sum::<f64>()
                / den)
                .max(0.0)
        };
        for i in 0..coords.len() {
            d[i] = [-g[i][0] + beta * d[i][0], -g[i][1] + beta * d[i][1]];
        }
        g_prev = g.clone();
    }
    coords.into_iter().map(|p| (p[0], p[1])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dirty_egen_gradient_finite_diff() {
        let orig = vec![0.0_f64; 4 * 4 * 4];
        let loops = vec![vec![0, 1, 2, 3]];
        let mut r = DirtyRenderer::new(4, 4, &orig, &loops, &[[1.0, 0.5, 0.25, 1.0]], &[-1], 4);
        let c = [[0.7, 0.7], [3.2, 0.7], [3.2, 3.2], [0.7, 3.2]];
        let (_, grad) = r.eval_egen_and_grad(&c);
        let eps = 1e-6;
        let (mut cp, mut cm) = (c, c);
        cp[0][0] += eps;
        cm[0][0] -= eps;
        let fd = (r.eval_egen_and_grad(&cp).0 - r.eval_egen_and_grad(&cm).0) / (2.0 * eps);
        assert!(
            (grad[0][0] - fd).abs() < 1e-5,
            "grad={} fd={}",
            grad[0][0],
            fd
        );
    }

    #[test]
    fn test_hole_aware_effective_color_cg() {
        let mut orig = vec![1.0_f64; 6 * 6 * 4];
        for py in 2..4 {
            for px in 2..4 {
                orig[(py * 6 + px) * 4..(py * 6 + px) * 4 + 3].copy_from_slice(&[0.0, 0.5, 0.4]);
            }
        }
        let coords = vec![
            (0.0, 0.0),
            (6.0, 0.0),
            (6.0, 6.0),
            (0.0, 6.0),
            (2.2, 2.2),
            (3.8, 2.2),
            (3.8, 3.8),
            (2.2, 3.8),
        ];
        let out = run_cg_phase_native(
            6,
            6,
            &orig,
            &coords,
            &coords,
            &[true, true, true, true, false, false, false, false],
            &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
            &[[1.0, 1.0, 1.0, 1.0], [0.0, 0.5, 0.4, 1.0]],
            &[-1, 0],
            &[32, 4],
            &vec![vec![false; 4]; 2],
            1,
            0.05,
            0.1,
            5.0,
            1.5,
            1.5,
            10,
            40,
            5,
            0.2,
            0.3,
            1e-6,
            1e-6,
        );
        assert!(out[4].0 < 2.2 && out[4].1 < 2.2, "got {:?}", out[4]);
    }
}
