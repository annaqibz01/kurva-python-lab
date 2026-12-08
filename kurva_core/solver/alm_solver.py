"""Sub-Solver 3C: Augmented Lagrangian + Sparse Levenberg-Marquardt curve solver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from kurva_core.solver.alm_pack import cubic_xing_penalty, pack_primitives, unpack_primitives
from kurva_core.solver.lbfgs_numba import bilinear_sample_2d
from kurva_core.solver.primitives import Primitive
from kurva_core.solver.structural_relations import StructuralRelation


@dataclass(frozen=True, slots=True)
class ALMResult:
    """Output of Sub-Solver 3C joint curve-level ALM + Sparse LM optimization."""

    face_primitives: dict[int, list[Primitive]]
    accepted_relations: int
    rejected_relations: int
    iterations: int
    final_energy: float


def _eval_residuals(
    theta: np.ndarray,
    theta0: np.ndarray,
    prim_map: dict[tuple[int, int], tuple[str, list[int]]],
    relations: list[StructuralRelation],
    udf: np.ndarray | None,
    w_anchor: float,
    w_fair: float,
    rho: float,
    lam_h: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Build residual vector [data; xing; sqrt(rho)*h_eq] and return data energy."""
    res: list[float] = [w_anchor * float(theta[k] - theta0[k]) for k in range(theta.shape[0])]

    if udf is not None:
        xs_list: list[float] = []
        ys_list: list[float] = []
        for kind, idx in prim_map.values():
            if kind == "line":
                xs_list.append(0.5 * (theta[idx[0]] + theta[idx[2]]))
                ys_list.append(0.5 * (theta[idx[1]] + theta[idx[3]]))
            elif kind == "cubic":
                cx = 0.125 * (
                    theta[idx[0]] + 3.0 * theta[idx[2]] + 3.0 * theta[idx[4]] + theta[idx[6]]
                )
                cy = 0.125 * (
                    theta[idx[1]] + 3.0 * theta[idx[3]] + 3.0 * theta[idx[5]] + theta[idx[7]]
                )
                xs_list.append(cx)
                ys_list.append(cy)
        if xs_list:
            u_vals = bilinear_sample_2d(
                udf, np.asarray(xs_list, dtype=np.float64), np.asarray(ys_list, dtype=np.float64)
            )
            res.extend(0.5 * float(uv) for uv in u_vals)

    data_len = len(res)
    for kind, idx in prim_map.values():
        if kind == "cubic":
            p0 = (float(theta[idx[0]]), float(theta[idx[1]]))
            p1 = (float(theta[idx[2]]), float(theta[idx[3]]))
            p2 = (float(theta[idx[4]]), float(theta[idx[5]]))
            p3 = (float(theta[idx[6]]), float(theta[idx[7]]))
            res.append(w_fair * cubic_xing_penalty(p0, p1, p2, p3))

    h_vals: list[float] = []
    for rel in relations:
        ea = prim_map.get((rel.a.face_id, rel.a.prim_idx))
        eb = prim_map.get((rel.b.face_id, rel.b.prim_idx)) if rel.b is not None else None
        if ea is None:
            continue
        ka, ia = ea
        if rel.kind == "horizontal" and ka == "line":
            h_vals.append(float(theta[ia[3]] - theta[ia[1]]))
        elif rel.kind == "vertical" and ka == "line":
            h_vals.append(float(theta[ia[2]] - theta[ia[0]]))
        elif (
            rel.kind in ("parallel", "orthogonal", "collinear")
            and ka == "line"
            and eb is not None
            and eb[0] == "line"
        ):
            ib = eb[1]
            dx_a, dy_a = float(theta[ia[2]] - theta[ia[0]]), float(theta[ia[3]] - theta[ia[1]])
            dx_b, dy_b = float(theta[ib[2]] - theta[ib[0]]), float(theta[ib[3]] - theta[ib[1]])
            la, lb = max(math.hypot(dx_a, dy_a), 1e-6), max(math.hypot(dx_b, dy_b), 1e-6)
            ux_a, uy_a = dx_a / la, dy_a / la
            ux_b, uy_b = dx_b / lb, dy_b / lb
            if rel.kind == "orthogonal":
                h_vals.append(10.0 * (ux_a * ux_b + uy_a * uy_b))
            else:
                h_vals.append(10.0 * (ux_a * uy_b - uy_a * ux_b))
                if rel.kind == "collinear":
                    mx_b = 0.5 * (float(theta[ib[0]]) + float(theta[ib[2]]))
                    my_b = 0.5 * (float(theta[ib[1]]) + float(theta[ib[3]]))
                    off = (mx_b - float(theta[ia[0]])) * (-uy_a) + (
                        my_b - float(theta[ia[1]])
                    ) * ux_a
                    h_vals.append(off)
        elif (
            rel.kind == "concentric"
            and eb is not None
            and ka in ("arc", "circle")
            and eb[0] in ("arc", "circle")
        ):
            h_vals.append(float(theta[ia[0]] - theta[eb[1][0]]))
            h_vals.append(float(theta[ia[1]] - theta[eb[1][1]]))
        elif (
            rel.kind == "equal_radius"
            and eb is not None
            and ka in ("arc", "circle")
            and eb[0] in ("arc", "circle")
        ):
            h_vals.append(float(theta[ia[2]] - theta[eb[1][2]]))
        elif rel.kind == "mirror" and eb is not None and rel.axis is not None:
            nx, ny, d_ax = rel.axis
            ma_x = 0.5 * float(theta[ia[0]] + theta[ia[2]]) if ka == "line" else float(theta[ia[0]])
            ma_y = 0.5 * float(theta[ia[1]] + theta[ia[3]]) if ka == "line" else float(theta[ia[1]])
            proj = ma_x * nx + ma_y * ny - d_ax
            rx, ry = ma_x - 2.0 * proj * nx, ma_y - 2.0 * proj * ny
            kb, ib = eb
            mb_x = 0.5 * float(theta[ib[0]] + theta[ib[2]]) if kb == "line" else float(theta[ib[0]])
            mb_y = 0.5 * float(theta[ib[1]] + theta[ib[3]]) if kb == "line" else float(theta[ib[1]])
            h_vals.extend([rx - mb_x, ry - mb_y])

    sr = math.sqrt(rho)
    for k, hv in enumerate(h_vals):
        lh = float(lam_h[k]) if k < lam_h.shape[0] else 0.0
        res.append(sr * hv + lh / max(sr, 1e-6))

    arr = np.asarray(res, dtype=np.float64)
    return arr, 0.5 * float(np.sum(arr[:data_len] ** 2))


def _run_alm_lm(
    theta0: np.ndarray,
    prim_map: dict[tuple[int, int], tuple[str, list[int]]],
    locked_mask: list[bool],
    relations: list[StructuralRelation],
    udf: np.ndarray | None,
    max_alm_iters: int = 6,
    tau_snap: float = 2.5,
) -> tuple[np.ndarray, int, float]:
    """Run Sparse LM inner steps inside ALM outer loop with Soft Rejection."""
    n = theta0.shape[0]
    if n == 0:
        return theta0.copy(), 0, 0.0
    theta = theta0.copy()
    rho = 4.0
    lam_h = np.zeros(max(1, len(relations) * 2), dtype=np.float64)
    prev_e = float("inf")
    iters_done = 0
    eps = 1e-4

    for _outer in range(max_alm_iters):
        iters_done += 1
        r0, _ = _eval_residuals(theta, theta0, prim_map, relations, udf, 0.5, 4.0, rho, lam_h)
        m = r0.shape[0]
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for j in range(n):
            if locked_mask[j]:
                continue
            theta[j] += eps
            r1, _ = _eval_residuals(theta, theta0, prim_map, relations, udf, 0.5, 4.0, rho, lam_h)
            theta[j] -= eps
            diff = (r1 - r0) / eps
            for ri in np.nonzero(np.abs(diff) > 1e-9)[0]:
                rows.append(int(ri))
                cols.append(j)
                vals.append(float(diff[ri]))
        if not vals:
            break
        jac = sparse.csc_matrix((vals, (rows, cols)), shape=(m, n))
        jtj = jac.T @ jac + 1e-2 * sparse.eye(n, format="csc")
        delta = spsolve(jtj, -(jac.T @ r0))
        theta = theta + np.clip(delta, -1.5, 1.5)
        e_tot = 0.5 * float(np.sum(r0 * r0))
        if abs(prev_e - e_tot) < 1e-4:
            break
        prev_e = e_tot
        rho = min(rho * 2.5, 250.0)

    _, final_data = _eval_residuals(theta, theta0, prim_map, [], udf, 0.5, 4.0, 1.0, lam_h)
    if relations and final_data > tau_snap * max(1, len(relations)):
        return theta0.copy(), iters_done, final_data
    return theta, iters_done, final_data


def solve_alm_curves(
    face_primitives: dict[int, list[Primitive]],
    relations: list[StructuralRelation],
    udf: np.ndarray | None = None,
    locked_coords: set[tuple[float, float]] | None = None,
    tau_snap: float = 2.5,
) -> ALMResult:
    """Joint Sub-Solver 3C optimization with structural relations and Soft Rejection."""
    locks = locked_coords or set()
    theta0, prim_map, locked_mask = pack_primitives(face_primitives, locks)
    if theta0.shape[0] == 0:
        return ALMResult(face_primitives, 0, 0, 0, 0.0)

    t_all, it_all, e_all = _run_alm_lm(
        theta0, prim_map, locked_mask, relations, udf, max_alm_iters=6, tau_snap=tau_snap
    )
    if (
        not relations
        or (np.max(np.abs(t_all - theta0)) <= 2.5 and e_all <= tau_snap * max(1, len(relations)))
    ):
        updated = unpack_primitives(t_all, face_primitives, prim_map)
        return ALMResult(updated, len(relations), 0, it_all, float(e_all))

    groups: dict[int, list[StructuralRelation]] = {}
    for rel in relations:
        groups.setdefault(rel.group_id, []).append(rel)

    accepted: list[StructuralRelation] = []
    rejected_count = 0
    for rels in groups.values():
        cand = accepted + rels
        t_c, _, e_c = _run_alm_lm(
            theta0, prim_map, locked_mask, cand, udf, max_alm_iters=3, tau_snap=tau_snap
        )
        if np.max(np.abs(t_c - theta0)) <= 2.5 and e_c <= tau_snap * max(1, len(cand)):
            accepted.extend(rels)
        else:
            rejected_count += len(rels)

    theta_opt, iters, e_fin = _run_alm_lm(
        theta0, prim_map, locked_mask, accepted, udf, max_alm_iters=6, tau_snap=tau_snap
    )
    updated = unpack_primitives(theta_opt, face_primitives, prim_map)
    return ALMResult(updated, len(accepted), rejected_count, iters, float(e_fin))


__all__ = ["ALMResult", "cubic_xing_penalty", "solve_alm_curves"]
