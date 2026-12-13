"""Stage 5 Polak-Ribiere Conjugate Gradient optimizer with AngularPrior, AirPressure, and GenerativeModel."""

from __future__ import annotations

import math

import kurva_robust
import numpy as np
from numpy.typing import NDArray

from kurva_core.inference.profile_presets import EngineParameters, OptimizerPhaseSettings
from kurva_core.topology.dcel import BoundaryGraph
from kurva_core.topology.regions import CE_FLAG_PUNCTURED, shoelace_area

FloatArray = NDArray[np.float64]


def _compute_prior_energy_and_grad(
    coords: FloatArray,
    init_coords: FloatArray,
    graph: BoundaryGraph,
    w_prior: float,
    w_len_pen: float,
    w_air: float,
) -> tuple[float, FloatArray]:
    """Compute AngularPrior + AirPressure (< 8 px) energy and analytical/local gradient."""
    energy = 0.0
    grad = np.zeros_like(coords)

    for reg in graph.regions:
        ces = reg.contour_elements
        m = len(ces)
        if m < 3:
            continue
        ids = [ce.node_idx for ce in ces]

        # Small regions (< 8 pixels): quadratic prior + AirPressure area preservation
        if reg.pixel_count < 8:
            for nid in ids:
                diff = coords[nid] - init_coords[nid]
                energy += w_prior * float(np.dot(diff, diff))
                grad[nid] += 2.0 * w_prior * diff
            pts = [(float(coords[nid, 0]), float(coords[nid, 1])) for nid in ids]
            area_act = abs(shoelace_area(pts))
            diff_a = area_act - float(reg.pixel_count)
            energy += w_prior * w_air * diff_a * diff_a
            sign_a = 1.0 if shoelace_area(pts) >= 0.0 else -1.0
            scale_a = 2.0 * w_prior * w_air * diff_a * sign_a * 0.5
            for k in range(m):
                np_id = ids[(k - 1) % m]
                nc_id = ids[k]
                nn_id = ids[(k + 1) % m]
                grad[nc_id, 0] += scale_a * (coords[nn_id, 1] - coords[np_id, 1])
                grad[nc_id, 1] += scale_a * (coords[np_id, 0] - coords[nn_id, 0])
            continue

        # AngularPrior on non-punctured vertices
        for k in range(m):
            if (ces[k].flags & CE_FLAG_PUNCTURED) != 0:
                continue
            i0 = ids[(k - 1) % m]
            i1 = ids[k]
            i2 = ids[(k + 1) % m]
            e1 = coords[i1] - coords[i0]
            e2 = coords[i2] - coords[i1]
            l1 = max(float(np.linalg.norm(e1)), 1e-6)
            l2 = max(float(np.linalg.norm(e2)), 1e-6)
            t1 = e1 / l1
            t2 = e2 / l2
            dot_t = float(np.clip(np.dot(t1, t2), -1.0, 1.0))
            ang_term = math.sqrt(max(2.0 - 2.0 * dot_t + 0.001, 1e-9))

            s1 = max(float(np.linalg.norm(init_coords[i1] - init_coords[i0])), 1e-4)
            s2 = max(float(np.linalg.norm(init_coords[i2] - init_coords[i1])), 1e-4)
            len_diff = (l2 / s2) - (l1 / s1)
            energy += w_prior * (ang_term + w_len_pen * len_diff * len_diff)

            # Analytical gradient wrt i0, i1, i2
            d_ang_dd = -1.0 / ang_term
            dt1 = (t2 - dot_t * t1) / l1
            dt2 = (t1 - dot_t * t2) / l2
            g_i0 = w_prior * (-d_ang_dd * dt1 + 2.0 * w_len_pen * len_diff * (t1 / s1))
            g_i2 = w_prior * (d_ang_dd * dt2 + 2.0 * w_len_pen * len_diff * (t2 / s2))
            g_i1 = -(g_i0 + g_i2)
            grad[i0] += g_i0
            grad[i1] += g_i1
            grad[i2] += g_i2

    return energy, grad


def _has_inversion(coords: FloatArray, graph: BoundaryGraph) -> bool:
    """Check signed turning-angle sum |sum(delta_theta) - 2*pi| > 0.001."""
    for reg in graph.regions:
        ces = reg.contour_elements
        m = len(ces)
        if m < 3:
            continue
        pts = coords[[ce.node_idx for ce in ces]]
        turn_sum = 0.0
        for k in range(m):
            e1 = pts[k] - pts[(k - 1) % m]
            e2 = pts[(k + 1) % m] - pts[k]
            ang = math.atan2(float(e1[0] * e2[1] - e1[1] * e2[0]), float(np.dot(e1, e2)))
            turn_sum += ang
        if abs(abs(turn_sum) - 2.0 * math.pi) > 0.001:
            return True
    return False


def _eval_objective(
    coords: FloatArray,
    init_coords: FloatArray,
    graph: BoundaryGraph,
    orig_rgba_flat: list[float],
    region_loops: list[list[int]],
    region_colors: list[list[float]],
    meas_type: int,
    w_prior: float,
    w_len_pen: float,
    params: EngineParameters,
    locked_mask: NDArray[np.bool_],
) -> tuple[float, FloatArray]:
    e_prior, g_prior = _compute_prior_energy_and_grad(
        coords, init_coords, graph, w_prior, w_len_pen, params.air_pressure_weight
    )
    e_meas = 0.0
    g_meas = np.zeros_like(coords)

    if meas_type == 1 and orig_rgba_flat and region_loops:
        nodes_xy = [(float(coords[i, 0]), float(coords[i, 1])) for i in range(len(coords))]
        _, e_meas, n_grad = kurva_robust.rasterize_shoelace_e_gen(
            graph.width, graph.height, orig_rgba_flat, nodes_xy, region_loops, region_colors
        )
        g_meas = np.asarray(n_grad, dtype=np.float64)
    elif meas_type == 2:
        diff = coords - init_coords
        dist = np.linalg.norm(diff, axis=1)
        excess = np.maximum(0.0, dist - 0.7)
        e_meas = float(np.sum(excess * excess))
        scale = np.where(dist > 1e-9, 2.0 * excess / np.maximum(dist, 1e-9), 0.0)
        g_meas = diff * scale[:, None]
    else:
        diff = coords - init_coords
        e_meas = float(np.sum(diff * diff))
        g_meas = 2.0 * diff

    if _has_inversion(coords, graph):
        e_meas *= params.anti_inv_pot_meas_scale
        g_meas *= params.anti_inv_pot_meas_scale
        e_prior *= params.anti_inv_pot_prior_scale
        g_prior *= params.anti_inv_pot_prior_scale

    total_grad = g_prior + g_meas
    total_grad[locked_mask] = 0.0
    return e_prior + e_meas, total_grad


def run_polak_ribiere_cg_phase(
    graph: BoundaryGraph,
    image_f: FloatArray,
    params: EngineParameters,
    phase_idx: int,
) -> None:
    """Execute one phase of Polak-Ribiere CG with backtracking/quadratic line search."""
    if not params.is_enabled[phase_idx]:
        return
    cfg: OptimizerPhaseSettings = params.phases[phase_idx]
    w_prior = params.prior_strengths[phase_idx]
    w_len_pen = params.length_penalty_weights[phase_idx]
    meas_type = params.measurement_types[phase_idx]

    n_nodes = len(graph.nodes)
    if n_nodes == 0:
        return

    coords = np.array([[nd.x, nd.y] for nd in graph.nodes], dtype=np.float64)
    init_coords = np.array([[nd.init_x, nd.init_y] for nd in graph.nodes], dtype=np.float64)
    locked = np.array([nd.is_locked or nd.is_deleted for nd in graph.nodes], dtype=bool)

    orig_flat = image_f.reshape(-1).tolist() if image_f.size > 0 else []
    region_loops = [[ce.node_idx for ce in r.contour_elements] for r in graph.regions if len(r.contour_elements) >= 3]
    region_colors = [list(r.rgba_f) for r in graph.regions if len(r.contour_elements) >= 3]

    f_val, g = _eval_objective(
        coords, init_coords, graph, orig_flat, region_loops, region_colors,
        meas_type, w_prior, w_len_pen, params, locked
    )
    d = -g.copy()
    g_prev = g.copy()

    for it in range(cfg.cg_max_iter):
        g_norm = float(np.linalg.norm(g))
        if it >= cfg.cg_min_iter and g_norm <= cfg.cg_abs_tol:
            break

        step_norm = float(np.max(np.linalg.norm(d, axis=1)))
        d_dir = d * (cfg.cg_max_step_size / step_norm) if step_norm > cfg.cg_max_step_size else d

        alpha = cfg.cg_step_fraction
        accepted = False
        for _ in range(6):
            cand = coords + alpha * d_dir
            cand[:, 0] = np.clip(cand[:, 0], 0.0, float(graph.width))
            cand[:, 1] = np.clip(cand[:, 1], 0.0, float(graph.height))
            f_new, g_new = _eval_objective(
                cand, init_coords, graph, orig_flat, region_loops, region_colors,
                meas_type, w_prior, w_len_pen, params, locked
            )
            if f_new <= f_val:
                rel = abs(f_val - f_new) / max(abs(f_val), 1.0)
                coords, f_val, g = cand, f_new, g_new
                accepted = True
                if it >= cfg.cg_min_iter and rel < cfg.cg_rel_tol:
                    for i, nd in enumerate(graph.nodes):
                        nd.x, nd.y = float(coords[i, 0]), float(coords[i, 1])
                    return
                break
            alpha *= 0.5

        if not accepted:
            d = -g.copy()
            continue

        if (it + 1) % max(1, cfg.cg_iter_for_restart) == 0:
            beta = 0.0
        else:
            denom = max(float(np.sum(g_prev * g_prev)), 1e-12)
            beta = max(0.0, float(np.sum(g * (g - g_prev))) / denom)
        d = -g + beta * d
        g_prev = g.copy()

    for i, nd in enumerate(graph.nodes):
        nd.x, nd.y = float(coords[i, 0]), float(coords[i, 1])
