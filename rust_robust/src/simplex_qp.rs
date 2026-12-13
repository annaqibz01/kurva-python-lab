//! Stack-allocated Schur-complement Cholesky active-set simplex QP solver for m <= 9.

const REG_EPS: f64 = 0.01;
const NEG_ACTIVE_THRESH: f64 = -0.0001;
const MAX_M: usize = 9;

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn solve_cholesky(n: usize, a: &[[f64; MAX_M]; MAX_M], b: &[f64; MAX_M]) -> Option<[f64; MAX_M]> {
    let mut l = [[0.0_f64; MAX_M]; MAX_M];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for (li_k, lj_k) in l[i].iter().zip(l[j].iter()).take(j) {
                sum -= li_k * lj_k;
            }
            if i == j {
                if sum <= 1e-15 {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut y = [0.0_f64; MAX_M];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = [0.0_f64; MAX_M];
    for ii in 0..n {
        let i = n - 1 - ii;
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    Some(x)
}

/// Solve min_w 0.5 ||C w - p||^2 + 0.01 ||w||^2 s.t. sum(w) = 1, w >= 0 for m in 1..=9.
pub fn solve_simplex_qp_slice(p: [f64; 4], colors: &[[f64; 4]]) -> [f64; MAX_M] {
    let mut w = [0.0_f64; MAX_M];
    let m = colors.len().min(MAX_M);
    if m == 0 {
        return w;
    }
    if m == 1 {
        w[0] = 1.0;
        return w;
    }
    if m == 2 {
        let d = [
            colors[1][0] - colors[0][0],
            colors[1][1] - colors[0][1],
            colors[1][2] - colors[0][2],
            colors[1][3] - colors[0][3],
        ];
        let d2 = dot4(d, d);
        if d2 < 1e-12 {
            w[0] = 0.5;
            w[1] = 0.5;
            return w;
        }
        let diff = [
            p[0] - colors[0][0],
            p[1] - colors[0][1],
            p[2] - colors[0][2],
            p[3] - colors[0][3],
        ];
        let t = dot4(diff, d) / d2;
        let w1 = (t + (1.0 - 2.0 * t) * (REG_EPS / (d2 + 2.0 * REG_EPS))).clamp(0.0, 1.0);
        w[0] = 1.0 - w1;
        w[1] = w1;
        return w;
    }

    let mut h_full = [[0.0_f64; MAX_M]; MAX_M];
    let mut g_full = [0.0_f64; MAX_M];
    for i in 0..m {
        g_full[i] = dot4(colors[i], p);
        for j in i..m {
            let v = dot4(colors[i], colors[j]) + if i == j { REG_EPS } else { 0.0 };
            h_full[i][j] = v;
            h_full[j][i] = v;
        }
    }

    let mut free = [true; MAX_M];
    for _ in 0..(2 * m + 4) {
        let mut idx_map = [0usize; MAX_M];
        let mut nf = 0usize;
        for (i, &is_free) in free.iter().enumerate().take(m) {
            if is_free {
                idx_map[nf] = i;
                nf += 1;
            }
        }
        if nf == 0 {
            w[0] = 1.0;
            return w;
        }
        if nf == 1 {
            w = [0.0; MAX_M];
            w[idx_map[0]] = 1.0;
            return w;
        }

        let mut h_sub = [[0.0_f64; MAX_M]; MAX_M];
        let mut g_sub = [0.0_f64; MAX_M];
        let mut ones = [0.0_f64; MAX_M];
        for r in 0..nf {
            let ir = idx_map[r];
            g_sub[r] = g_full[ir];
            ones[r] = 1.0;
            for c in 0..nf {
                h_sub[r][c] = h_full[ir][idx_map[c]];
            }
        }

        let (Some(u), Some(v)) = (
            solve_cholesky(nf, &h_sub, &g_sub),
            solve_cholesky(nf, &h_sub, &ones),
        ) else {
            w = [0.0; MAX_M];
            w[idx_map[0]] = 1.0;
            return w;
        };

        let sum_u: f64 = u.iter().take(nf).sum();
        let sum_v: f64 = v.iter().take(nf).sum();
        let mu = if sum_v.abs() > 1e-15 {
            (1.0 - sum_u) / sum_v
        } else {
            0.0
        };

        w = [0.0; MAX_M];
        let mut worst_idx: Option<usize> = None;
        let mut worst_val = NEG_ACTIVE_THRESH;
        for r in 0..nf {
            let val = u[r] + mu * v[r];
            w[idx_map[r]] = val;
            if val < worst_val {
                worst_val = val;
                worst_idx = Some(idx_map[r]);
            }
        }

        if let Some(k) = worst_idx {
            free[k] = false;
        } else {
            break;
        }
    }

    let mut total = 0.0;
    for val in w.iter_mut().take(m) {
        if *val < 0.0 {
            *val = 0.0;
        }
        total += *val;
    }
    if total > 1e-15 {
        for val in w.iter_mut().take(m) {
            *val /= total;
        }
    } else {
        w[0] = 1.0;
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qp_m1_and_m2() {
        let w1 = solve_simplex_qp_slice([0.2, 0.3, 0.4, 1.0], &[[0.9, 0.1, 0.1, 1.0]]);
        assert!((w1[0] - 1.0).abs() < 1e-12);

        let c2 = [[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]];
        let w2 = solve_simplex_qp_slice([0.5, 0.5, 0.5, 1.0], &c2);
        assert!((w2[0] + w2[1] - 1.0).abs() < 1e-12);
        assert!((w2[0] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_qp_m4_simplex_constraints() {
        let c4 = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        let w = solve_simplex_qp_slice([0.4, 0.3, 0.1, 1.0], &c4);
        let sum: f64 = w.iter().take(4).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        for &val in w.iter().take(4) {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_qp_degenerate_identical_colors() {
        let same = [[0.3, 0.6, 0.9, 1.0]; 6];
        let w = solve_simplex_qp_slice([0.3, 0.6, 0.9, 1.0], &same);
        let sum: f64 = w.iter().take(6).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        for &val in w.iter().take(6) {
            assert!(val >= 0.0);
        }
    }
}
