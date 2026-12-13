"""Stage 5 ContourSmoother: 2x2 sub-pixel node initialization, 7-node corner puncturing, and 3-phase CG."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from kurva_core.inference.profile_presets import EngineParameters, get_profile_preset
from kurva_core.solver.subpixel_lbfgs import run_polak_ribiere_cg_phase
from kurva_core.topology.dcel import BoundaryGraph
from kurva_core.topology.regions import CE_FLAG_PUNCTURED, NODE_FLAG_LOCKED, NODE_TYPE_BRANCH_OR_PUNCTURED
from kurva_core.topology.subpixel_psf_renderer import compute_pixel_weights_qp

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]

_SQRT2_4 = math.sqrt(2.0) / 4.0


def initialize_node_positions(
    graph: BoundaryGraph,
    image_f: FloatArray,
    label_map: IntArray,
    seg_means: FloatArray,
    perturbation_range: float = 0.01,
    seed: int = 42,
) -> None:
    """Initialize sub-pixel node shifts from 2x2 surrounding pixels and lock margin nodes."""
    h, w = image_f.shape[:2]
    rng = np.random.default_rng(seed)

    for nd in graph.nodes:
        if nd.is_deleted:
            continue
        ix = int(round(nd.init_x))
        iy = int(round(nd.init_y))
        if ix <= 1.1 or ix >= w - 1.1 or iy <= 1.1 or iy >= h - 1.1:
            nd.flags |= NODE_FLAG_LOCKED
            continue

        # 2x2 surrounding pixels: (ix-1, iy-1), (ix, iy-1), (ix-1, iy), (ix, iy)
        coords_2x2 = ((ix - 1, iy - 1), (ix, iy - 1), (ix - 1, iy), (ix, iy))
        nids = [int(label_map[py, px]) for px, py in coords_2x2]
        unique_ids = list(dict.fromkeys(nids))
        if len(unique_ids) >= 2:
            cols = [seg_means[uid].tolist() for uid in unique_ids[:9]]
            fg_id = unique_ids[0]
            fg_w: list[float] = []
            for px, py in coords_2x2:
                wts = compute_pixel_weights_qp(image_f[py, px], cols)
                fg_w.append(wts[0] if wts else (1.0 if int(label_map[py, px]) == fg_id else 0.0))
            w00, w10, w01, w11 = fg_w
            dx = float(np.clip(_SQRT2_4 * ((w10 + w11) - (w00 + w01)), -0.333, 0.333))
            dy = float(np.clip(_SQRT2_4 * ((w01 + w11) - (w00 + w10)), -0.333, 0.333))
        else:
            dx, dy = 0.0, 0.0

        jx = float(rng.uniform(-perturbation_range, perturbation_range))
        jy = float(rng.uniform(-perturbation_range, perturbation_range))
        nd.x = float(np.clip(nd.init_x + dx + jx, 0.0, float(w)))
        nd.y = float(np.clip(nd.init_y + dy + jy, 0.0, float(h)))


def extract_7node_corner_features(pts: list[tuple[float, float]], idx: int) -> list[float]:
    """Extract 21-element geometric descriptor u[0..20] from a 7-node contour window."""
    m = len(pts)
    win = [pts[(idx + offset) % m] for offset in range(-3, 4)]
    u = [0.0] * 21
    p_c = win[3]
    p_prev = win[2]
    p_next = win[4]

    e1 = (p_c[0] - p_prev[0], p_c[1] - p_prev[1])
    e2 = (p_next[0] - p_c[0], p_next[1] - p_c[1])
    l1 = max(math.hypot(e1[0], e1[1]), 1e-9)
    l2 = max(math.hypot(e2[0], e2[1]), 1e-9)
    cos_theta = max(-1.0, min(1.0, (e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2)))
    turn_angle = math.acos(cos_theta)

    # Outer span turning angle
    eo1 = (p_c[0] - win[0][0], p_c[1] - win[0][1])
    eo2 = (win[6][0] - p_c[0], win[6][1] - p_c[1])
    lo1 = max(math.hypot(eo1[0], eo1[1]), 1e-9)
    lo2 = max(math.hypot(eo2[0], eo2[1]), 1e-9)
    cos_outer = max(-1.0, min(1.0, (eo1[0] * eo2[0] + eo1[1] * eo2[1]) / (lo1 * lo2)))
    outer_angle = math.acos(cos_outer)

    u[0] = min(l1, l2) / max(l1, l2)
    u[2] = abs(cos_theta)
    u[6] = turn_angle
    u[8] = abs(turn_angle - outer_angle)
    u[15] = l1 + l2
    u[16] = abs(l1 - l2) / max(l1 + l2, 1e-9)
    return u


def puncture_corners(
    graph: BoundaryGraph,
    flatness_thresh: float = 0.4,
    corner_thresh: float = 1.0,
) -> int:
    """Detect and puncture sharp corners (node_type = 3, ce_flags |= 1)."""
    count = 0
    for reg in graph.regions:
        ces = reg.contour_elements
        m = len(ces)
        if m < 7:
            continue
        pts = [(graph.nodes[ce.node_idx].x, graph.nodes[ce.node_idx].y) for ce in ces]
        for k, ce in enumerate(ces):
            nd = graph.nodes[ce.node_idx]
            if nd.is_branch_or_punctured:
                ce.flags |= CE_FLAG_PUNCTURED
                continue
            u = extract_7node_corner_features(pts, k)
            turn_angle = u[6]
            flatness = u[8]
            if turn_angle >= corner_thresh and flatness >= flatness_thresh:
                nd.node_type = NODE_TYPE_BRANCH_OR_PUNCTURED
                ce.flags |= CE_FLAG_PUNCTURED
                count += 1
    return count


def smooth_contours(
    graph: BoundaryGraph,
    image_f: FloatArray,
    label_map: IntArray,
    seg_means: FloatArray,
    params: EngineParameters,
) -> BoundaryGraph:
    """Run Stage 5 ContourSmoother: 2x2 init + 3-phase CG + corner puncturing."""
    initialize_node_positions(graph, image_f, label_map, seg_means, params.perturbation_range)
    for phase_idx in range(3):
        if params.do_puncture_corners[phase_idx]:
            puncture_corners(graph, params.puncture_flatness_thresh, params.puncture_corner_thresh)
        run_polak_ribiere_cg_phase(graph, image_f, params, phase_idx)
    return graph


def smooth_planar_graph(graph: BoundaryGraph, image_f: FloatArray | None = None) -> BoundaryGraph:
    """Compatibility wrapper for smoothing a BoundaryGraph."""
    params = get_profile_preset("logo_aa", 1)
    img = np.ones((graph.height, graph.width, 4), dtype=np.float64) if image_f is None else image_f
    for phase_idx in range(3):
        if params.do_puncture_corners[phase_idx]:
            puncture_corners(graph, params.puncture_flatness_thresh, params.puncture_corner_thresh)
        run_polak_ribiere_cg_phase(graph, img, params, phase_idx)
    return graph
