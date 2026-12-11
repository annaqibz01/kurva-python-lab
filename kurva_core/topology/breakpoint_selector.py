"""Discrete elastica energy and global C0 breakpoint selection."""

from __future__ import annotations

import math

import numpy as np

from kurva_core.export.svg_planar_exporter import BezierSegment
from kurva_core.topology.bezier_fitter import enforce_g1_joints, fit_subchain_recursive
from kurva_core.topology.subpixel_psf_renderer import (
    BoundaryRibbon,
    compute_psf_data_energy,
    slice_ribbon,
)


def compute_elastica_energy(
    pts: np.ndarray,
    lambda1: float = 0.08,
    lambda2: float = 0.04,
    *,
    is_closed: bool = False,
) -> float:
    """Evaluate discrete bending and curvature-variation elastica energy."""
    n = len(pts)
    if n < 3:
        return 0.0
    d = (np.roll(pts, -1, axis=0) - pts) if is_closed else (pts[1:] - pts[:-1])
    ds = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
    tang = d / ds[:, None]

    if is_closed:
        t_prev, t_next = np.roll(tang, 1, axis=0), tang
        ds_avg = 0.5 * (np.roll(ds, 1) + ds)
    else:
        t_prev, t_next = tang[:-1], tang[1:]
        ds_avg = 0.5 * (ds[:-1] + ds[1:])

    cross = t_prev[:, 0] * t_next[:, 1] - t_prev[:, 1] * t_next[:, 0]
    dot = t_prev[:, 0] * t_next[:, 0] + t_prev[:, 1] * t_next[:, 1]
    kappa = np.arctan2(cross, dot) / np.maximum(ds_avg, 1e-6)
    e1 = float(np.sum(lambda1 * (kappa * kappa) * ds_avg))

    if len(kappa) < 2:
        return e1
    if is_closed:
        dk = np.roll(kappa, -1) - kappa
        ds_mid = 0.5 * (ds_avg + np.roll(ds_avg, -1))
    else:
        dk = kappa[1:] - kappa[:-1]
        ds_mid = 0.5 * (ds_avg[:-1] + ds_avg[1:])
    e2 = float(np.sum(lambda2 * ((dk / np.maximum(ds_mid, 1e-6)) ** 2) * ds_mid))
    return e1 + e2


def select_global_breakpoints(
    pts: np.ndarray,
    sampled: np.ndarray | None,
    ribbon: BoundaryRibbon | None,
    *,
    corner_angle_deg: float = 115.0,
    lambda1: float = 0.08,
    lambda2: float = 0.04,
    beta: float = 0.025,
    psf_sigma: float = 0.55,
    is_closed: bool = False,
) -> list[int]:
    """Select C0 corner breakpoints minimizing E_data + E_elastica + beta * N_corners."""
    n = len(pts)
    if n <= 4:
        return [0, n - 1] if (not is_closed and n >= 2) else [0]

    cos_thresh = math.cos(math.radians(180.0 - corner_angle_deg))
    scores = np.zeros(n, dtype=np.float64)
    start_i = 0 if is_closed else 2
    end_i = n if is_closed else n - 2
    for i in range(start_i, end_i):
        best_score = 0.0
        for step in (2, 4):
            if not is_closed and (i - step < 0 or i + step >= n):
                continue
            v1 = pts[i] - pts[(i - step) % n]
            v2 = pts[(i + step) % n] - pts[i]
            n1, n2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cos_t = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))
            if cos_t < cos_thresh:
                best_score = max(best_score, 1.0 - cos_t)
        neural = 0.0
        if sampled is not None and sampled.shape[1] >= 7:
            neural = max(float(sampled[i, 5]), float(sampled[i, 6]))
        if neural >= 0.45 and best_score > 0.15:
            best_score = max(best_score, neural + 0.5)
        scores[i] = best_score

    cand_indices: list[int] = []
    for i in np.argsort(-scores):
        if scores[i] <= 0.0:
            break
        if any(abs(int(i) - c) <= 3 for c in cand_indices):
            continue
        cand_indices.append(int(i))

    selected: set[int] = set() if is_closed else {0, n - 1}
    smooth_s = ribbon.smooth_scale if ribbon is not None else 1.0
    l1_eff, l2_eff = lambda1 * smooth_s, lambda2 * smooth_s
    beta_eff = beta * max(ribbon.delta_e_ok if ribbon is not None else 0.5, 0.25)

    for c in cand_indices:
        if c in selected:
            continue
        if scores[c] >= 1.15:
            selected.add(c)
            continue
        lo, hi = max(0, c - 4), min(n, c + 5)
        win = pts[lo:hi].copy()
        rel_c = c - lo
        if len(win) < 5 or rel_c <= 1 or rel_c >= len(win) - 2:
            continue
        local_rib = slice_ribbon(ribbon, win, pad=3.0)
        e_with = (
            compute_elastica_energy(win[: rel_c + 1], l1_eff, l2_eff)
            + compute_elastica_energy(win[rel_c:], l1_eff, l2_eff)
        )
        win_smooth = win.copy()
        win_smooth[rel_c] = 0.5 * (win[rel_c - 1] + win[rel_c + 1])
        e_without = compute_elastica_energy(win_smooth, l1_eff, l2_eff)
        if local_rib is not None:
            e_with += compute_psf_data_energy(win, local_rib, sigma=psf_sigma)
            e_without += compute_psf_data_energy(win_smooth, local_rib, sigma=psf_sigma)
        if (e_without - e_with) > beta_eff:
            selected.add(c)

    if not selected:
        selected = {0, n // 2} if is_closed and n >= 4 else {0, n - 1}
    elif is_closed and len(selected) == 1 and n >= 4:
        c0 = next(iter(selected))
        selected.add((c0 + n // 2) % n)
    return sorted(selected)


def elastica_grad_interior(
    cur: np.ndarray, l1: float, l2: float, eps: float = 1e-5
) -> tuple[float, np.ndarray]:
    """Compute elastica energy and central-difference gradient wrt interior points."""
    e0 = compute_elastica_energy(cur, l1, l2)
    n_int = len(cur) - 2
    grad = np.zeros((n_int, 2), dtype=np.float64)
    if n_int <= 0 or (l1 == 0.0 and l2 == 0.0):
        return e0, grad
    work = cur.copy()
    inv_2eps = 0.5 / eps
    for i in range(n_int):
        for j in range(2):
            orig = work[i + 1, j]
            work[i + 1, j] = orig + eps
            ep = compute_elastica_energy(work, l1, l2)
            work[i + 1, j] = orig - eps
            em = compute_elastica_energy(work, l1, l2)
            work[i + 1, j] = orig
            grad[i, j] = (ep - em) * inv_2eps
    return e0, grad


def straight_segments_from_polyline(pts: np.ndarray) -> list[BezierSegment]:
    """Convert an exact grid/border polyline into minimal straight BezierSegments."""
    if len(pts) < 2:
        return []
    keep: list[int] = [0]
    for i in range(1, len(pts) - 1):
        v1, v2 = pts[i] - pts[keep[-1]], pts[i + 1] - pts[i]
        if abs(float(v1[0] * v2[1] - v1[1] * v2[0])) > 1e-6:
            keep.append(i)
    keep.append(len(pts) - 1)
    segs: list[BezierSegment] = []
    for k in range(len(keep) - 1):
        p0, p1 = pts[keep[k]], pts[keep[k + 1]]
        if float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) < 1e-9:
            continue
        c1, c2 = p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0
        segs.append(BezierSegment(
            (float(p0[0]), float(p0[1])), (float(c1[0]), float(c1[1])),
            (float(c2[0]), float(c2[1])), (float(p1[0]), float(p1[1])), is_line=True,
        ))
    return segs


def fit_optimized_span(
    pts: np.ndarray,
    ribbon: BoundaryRibbon | None,
    *,
    bezier_tolerance_px: float = 0.55,
    psf_sigma: float = 0.55,
    allow_primitive_snap: bool = True,
    line_curv_eps: float = 0.02,
) -> tuple[list[BezierSegment], int]:
    """Promote near-straight spans to exact lines or fit G1 cubic Beziers."""
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    chord_len = float(np.hypot(chord[0], chord[1]))
    if len(pts) <= 2:
        c1, c2 = p0 + chord / 3.0, p0 + (2.0 * chord) / 3.0
        seg = BezierSegment(
            (float(p0[0]), float(p0[1])), (float(c1[0]), float(c1[1])),
            (float(c2[0]), float(c2[1])), (float(p1[0]), float(p1[1])), is_line=True,
        )
        return [seg], 1

    if chord_len >= 1e-6:
        ux, uy = chord[0] / chord_len, chord[1] / chord_len
        rel = pts - p0
        max_dev = float(np.max(np.abs(rel[:, 0] * uy - rel[:, 1] * ux)))
        d = pts[1:] - pts[:-1]
        ds = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        tang = d / ds[:, None]
        max_kappa = 0.0
        if len(tang) >= 2:
            cross = tang[:-1, 0] * tang[1:, 1] - tang[:-1, 1] * tang[1:, 0]
            dot = tang[:-1, 0] * tang[1:, 0] + tang[:-1, 1] * tang[1:, 1]
            kappa = np.abs(np.arctan2(cross, dot)) / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-6)
            max_kappa = float(np.max(kappa))

        if max_kappa < line_curv_eps and max_dev < 0.35:
            local_rib = slice_ribbon(ribbon, pts, pad=3.0)
            ok_line = True
            if local_rib is not None:
                e_poly = compute_psf_data_energy(pts, local_rib, sigma=psf_sigma)
                e_line = compute_psf_data_energy(np.vstack([p0, p1]), local_rib, sigma=psf_sigma)
                ok_line = e_line <= (e_poly * 1.15 + 0.05)
            if ok_line:
                c1, c2 = p0 + chord / 3.0, p0 + (2.0 * chord) / 3.0
                seg = BezierSegment(
                    (float(p0[0]), float(p0[1])), (float(c1[0]), float(c1[1])),
                    (float(c2[0]), float(c2[1])), (float(p1[0]), float(p1[1])), is_line=True,
                )
                return [seg], 1

    segs, snapped = fit_subchain_recursive(
        pts, bezier_tolerance_px, allow_primitive_snap=allow_primitive_snap
    )
    return enforce_g1_joints(segs), snapped
