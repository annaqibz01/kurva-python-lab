"""Closed-loop Oklab planar face splitter for residual refinement."""

from __future__ import annotations

import numpy as np

from kurva_core.inference.oklab_quantizer import _kmeans_pp_oklab, _oklab_to_srgb_uint8
from kurva_core.topology.planar_graph import PlanarGraph


def split_worst_face(
    label_map: np.ndarray,
    graph: PlanarGraph,
    delta_e_map: np.ndarray,
    oklab: np.ndarray,
    min_area_px: int = 8,
    error_thresh: float = 0.012,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Locally split the highest-error PlanarFace into two Oklab sub-regions."""
    worst_face = None
    worst_err = error_thresh
    for face in graph.faces:
        if face.area_px < max(min_area_px * 3, 24):
            continue
        mask = graph.face_id_map == face.face_id
        if not np.any(mask):
            continue
        mean_err = float(np.mean(delta_e_map[mask]))
        if mean_err > worst_err:
            worst_err = mean_err
            worst_face = (face, mask)
    if worst_face is None:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    _, mask = worst_face
    pts = oklab[mask]
    centers = _kmeans_pp_oklab(pts, 2, max_iters=8)
    if float(np.linalg.norm(centers[0] - centers[1])) < 0.015:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    d0 = np.sum((pts - centers[0]) ** 2, axis=1)
    d1 = np.sum((pts - centers[1]) ** 2, axis=1)
    sub = d1 < d0
    if int(np.sum(sub)) < min_area_px or int(np.sum(~sub)) < min_area_px:
        return label_map, np.empty((0, 3), dtype=np.uint8), False

    new_lbl = int(np.max(label_map)) + 1
    out_map = label_map.copy()
    ys, xs = np.where(mask)
    out_map[ys[sub], xs[sub]] = new_lbl
    return out_map, _oklab_to_srgb_uint8(centers[1:2]), True
