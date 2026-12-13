//! AngularPrior, AirPressure (< 8 px), and turning-angle inversion check.

#[allow(clippy::too_many_arguments)]
pub fn eval_prior_and_inv(
    coords: &[[f64; 2]],
    init_coords: &[[f64; 2]],
    loops: &[Vec<usize>],
    pixel_counts: &[usize],
    punctured: &[Vec<bool>],
    w_prior: f64,
    w_len_pen: f64,
    w_air: f64,
) -> (f64, Vec<[f64; 2]>, bool) {
    let mut energy = 0.0;
    let mut grad = vec![[0.0_f64; 2]; coords.len()];
    let mut inverted = false;
    for (r_idx, lp) in loops.iter().enumerate() {
        let m = lp.len();
        if m < 3 {
            continue;
        }
        let mut turn_sum = 0.0;
        for k in 0..m {
            let (i0, i1, i2) = (lp[(k + m - 1) % m], lp[k], lp[(k + 1) % m]);
            let e1 = [coords[i1][0] - coords[i0][0], coords[i1][1] - coords[i0][1]];
            let e2 = [coords[i2][0] - coords[i1][0], coords[i2][1] - coords[i1][1]];
            turn_sum += (e1[0] * e2[1] - e1[1] * e2[0]).atan2(e1[0] * e2[0] + e1[1] * e2[1]);
        }
        if (turn_sum.abs() - 2.0 * std::f64::consts::PI).abs() > 0.001 {
            inverted = true;
        }
        if pixel_counts[r_idx] < 8 {
            let mut area2 = 0.0;
            for k in 0..m {
                let a = coords[lp[k]];
                let b = coords[lp[(k + 1) % m]];
                area2 += a[0] * b[1] - b[0] * a[1];
                let diff = [a[0] - init_coords[lp[k]][0], a[1] - init_coords[lp[k]][1]];
                energy += w_prior * (diff[0] * diff[0] + diff[1] * diff[1]);
                grad[lp[k]][0] += 2.0 * w_prior * diff[0];
                grad[lp[k]][1] += 2.0 * w_prior * diff[1];
            }
            let diff_a = 0.5 * area2.abs() - pixel_counts[r_idx] as f64;
            energy += w_prior * w_air * diff_a * diff_a;
            let sign_a = if area2 >= 0.0 { 1.0 } else { -1.0 };
            let scale_a = w_prior * w_air * diff_a * sign_a;
            for k in 0..m {
                let np = coords[lp[(k + m - 1) % m]];
                let nn = coords[lp[(k + 1) % m]];
                grad[lp[k]][0] += scale_a * (nn[1] - np[1]);
                grad[lp[k]][1] += scale_a * (np[0] - nn[0]);
            }
            continue;
        }
        for k in 0..m {
            if punctured
                .get(r_idx)
                .and_then(|v| v.get(k))
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let (i0, i1, i2) = (lp[(k + m - 1) % m], lp[k], lp[(k + 1) % m]);
            let e1 = [coords[i1][0] - coords[i0][0], coords[i1][1] - coords[i0][1]];
            let e2 = [coords[i2][0] - coords[i1][0], coords[i2][1] - coords[i1][1]];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1]).sqrt().max(1e-6);
            let l2 = (e2[0] * e2[0] + e2[1] * e2[1]).sqrt().max(1e-6);
            let t1 = [e1[0] / l1, e1[1] / l1];
            let t2 = [e2[0] / l2, e2[1] / l2];
            let dot_t = (t1[0] * t2[0] + t1[1] * t2[1]).clamp(-1.0, 1.0);
            let ang = (2.0 - 2.0 * dot_t + 0.001).max(1e-9).sqrt();
            let s1 = (init_coords[i1][0] - init_coords[i0][0])
                .hypot(init_coords[i1][1] - init_coords[i0][1])
                .max(1e-4);
            let s2 = (init_coords[i2][0] - init_coords[i1][0])
                .hypot(init_coords[i2][1] - init_coords[i1][1])
                .max(1e-4);
            let len_diff = (l2 / s2) - (l1 / s1);
            energy += w_prior * (ang + w_len_pen * len_diff * len_diff);
            let d_ang = -1.0 / ang;
            for a in 0..2 {
                let dt1 = (t2[a] - dot_t * t1[a]) / l1;
                let dt2 = (t1[a] - dot_t * t2[a]) / l2;
                let g0 = w_prior * (-d_ang * dt1 + 2.0 * w_len_pen * len_diff * (t1[a] / s1));
                let g2 = w_prior * (d_ang * dt2 + 2.0 * w_len_pen * len_diff * (t2[a] / s2));
                grad[i0][a] += g0;
                grad[i2][a] += g2;
                grad[i1][a] -= g0 + g2;
            }
        }
    }
    (energy, grad, inverted)
}
