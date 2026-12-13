"""Stage 3 SubPixelSegmenter & WeightsFinder: Simplex QP unmixing, beach merge, and 42f halo check."""

from __future__ import annotations

import kurva_robust
import numpy as np
from numpy.typing import NDArray

from kurva_core.inference.profile_presets import EngineParameters
from kurva_core.topology.watershed import would_change_topology

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


def compute_segment_means(image_f: FloatArray, labels: IntArray, n_segs: int) -> FloatArray:
    """Compute mean RGBA color per segment ID."""
    flat_img = image_f.reshape(-1, 4)
    flat_lbl = labels.ravel()
    counts = np.maximum(np.bincount(flat_lbl, minlength=n_segs), 1)
    means = np.zeros((n_segs, 4), dtype=np.float64)
    for c in range(4):
        means[:, c] = np.bincount(flat_lbl, weights=flat_img[:, c], minlength=n_segs) / counts
    return means


def compute_pixel_weights_qp(
    pixel_rgba: FloatArray,
    neighbor_colors: list[list[float]],
) -> list[float]:
    """Solve simplex QP via Rust kernel for 1..9 neighbor colors."""
    if not neighbor_colors:
        return []
    m = min(9, len(neighbor_colors))
    p = [float(pixel_rgba[0]), float(pixel_rgba[1]), float(pixel_rgba[2]), float(pixel_rgba[3])]
    cols = [[float(c[0]), float(c[1]), float(c[2]), float(c[3])] for c in neighbor_colors[:m]]
    return list(kurva_robust.simplex_qp_solve(p, cols))


def compute_pixel_cost(
    pixel_rgba: FloatArray,
    mix_rgba: FloatArray,
    w_self: float,
    self_weight_eps: float = 0.1,
    p_low: float = 0.01,
    p_high: float = 1.0,
) -> float:
    """Compute Stage 3 pixel reconstruction cost."""
    diff = pixel_rgba - mix_rgba
    recon = float(np.dot(diff, diff))
    return recon + p_low * max(0.0, 1.0 - w_self) + p_high * max(0.0, self_weight_eps - w_self)


def _neighbor_ids(labels: IntArray, y: int, x: int, radius: int = 1) -> list[int]:
    h, w = labels.shape
    own = int(labels[y, x])
    seen = [own]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                nid = int(labels[ny, nx])
                if nid not in seen:
                    seen.append(nid)
                    if len(seen) >= 9:
                        return seen
    return seen


def extract_42_halo_features(
    image_f: FloatArray,
    labels: IntArray,
    seg_id: int,
    seg_means: FloatArray,
) -> list[float]:
    """Extract 42-element segment halo feature vector with 1D RGBA PCA residual variance at index 41."""
    mask = labels == seg_id
    pts = image_f[mask]
    n_px = int(pts.shape[0])
    f = [0.0] * 42
    f[0] = float(n_px)
    if n_px == 0:
        return f

    h, w = labels.shape
    ys, xs = np.where(mask)
    interior = 0
    nb_ids: set[int] = set()
    for y, x in zip(ys.tolist(), xs.tolist()):
        is_int = True
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or int(labels[ny, nx]) != seg_id:
                is_int = False
                if 0 <= ny < h and 0 <= nx < w:
                    nb_ids.add(int(labels[ny, nx]))
        if is_int:
            interior += 1

    f[1] = float(interior) / max(float(n_px), 1.0)
    f[11] = float(len(nb_ids))
    f[14] = float(len(nb_ids))
    f[18] = float(len(nb_ids))
    f[19] = 1.0 if interior == 0 else 0.0
    f[20] = float(len(nb_ids))

    mean_c = np.mean(pts, axis=0)
    centered = pts - mean_c
    tot_var = float(np.mean(np.sum(centered * centered, axis=1)))
    f[5] = tot_var

    # 10-iteration power-method 1D RGBA PCA residual variance at index 41
    if n_px >= 2 and tot_var > 1e-12:
        cov = (centered.T @ centered) / float(n_px)
        v = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        for _ in range(10):
            nv = cov @ v
            nrm = float(np.linalg.norm(nv))
            if nrm > 1e-12:
                v = nv / nrm
        proj = centered @ v
        pca_var = float(np.mean(proj * proj))
        f[41] = max(0.0, (tot_var - pca_var) / max(tot_var, 1e-12))
    else:
        f[41] = 0.0

    if nb_ids:
        dists = [float(np.linalg.norm(mean_c - seg_means[nb])) for nb in nb_ids]
        f[22] = min(dists)
        f[23] = float(np.mean(dists))
        f[28] = max(dists)
    return f


def classify_shadow_halo(features_42: list[float], reduce_noise_order: int = 1) -> bool:
    """Clean-room classifier identifying thin anti-aliased halo/shadow slivers."""
    n_px = features_42[0]
    interior_ratio = features_42[1]
    n_neighbors = features_42[11]
    pca_resid = features_42[41]
    min_nb_dist = features_42[22]

    if n_px <= 0.0 or interior_ratio > 0.15:
        return False
    if n_neighbors >= 2.0 and pca_resid < 0.35 and min_nb_dist > 0.02:
        return reduce_noise_order >= 0
    return False


def run_subpixel_deblending(
    image_f: FloatArray,
    labels: IntArray,
    params: EngineParameters,
) -> tuple[IntArray, FloatArray, FloatArray]:
    """Run Stage 3 Simplex QP weights, beach sliver absorption, and halo cleanup."""
    out_labels = labels.copy()
    h, w = out_labels.shape
    n_segs = int(np.max(out_labels)) + 1
    seg_means = compute_segment_means(image_f, out_labels, n_segs)

    radius = 2 if params.use_connected_24_iteration else 1
    bnd_mask = np.zeros((h, w), dtype=bool)
    if h > 1:
        dv = out_labels[1:, :] != out_labels[:-1, :]
        bnd_mask[1:, :] |= dv
        bnd_mask[:-1, :] |= dv
    if w > 1:
        dh = out_labels[:, 1:] != out_labels[:, :-1]
        bnd_mask[:, 1:] |= dh
        bnd_mask[:, :-1] |= dh

    costs = np.zeros((h, w), dtype=np.float64)
    ys, xs = np.where(bnd_mask)
    if len(ys) > 0:
        yx_list = list(zip(ys.tolist(), xs.tolist()))
        nids_list = [_neighbor_ids(out_labels, y, x, radius=radius) for y, x in yx_list]
        px_list = [[float(image_f[y, x, c]) for c in range(4)] for y, x in yx_list]
        cols_list = [[[float(seg_means[nid, c]) for c in range(4)] for nid in nids] for nids in nids_list]
        wts_batch = kurva_robust.simplex_qp_batch(px_list, cols_list)
        for (y, x), nids, wts in zip(yx_list, nids_list, wts_batch):
            mix = np.zeros(4, dtype=np.float64)
            for wt, nid in zip(wts, nids):
                mix += wt * seg_means[nid]
            costs[y, x] = compute_pixel_cost(
                image_f[y, x],
                mix,
                wts[0] if wts else 1.0,
                params.self_weight_eps,
                params.self_weight_penalty_low,
                params.self_weight_penalty_high,
            )

    # Beach sliver absorption: 0-interior segments with low 4-neighbor ratio
    counts = np.bincount(out_labels.ravel(), minlength=n_segs)
    for sid in range(n_segs):
        if counts[sid] == 0 or counts[sid] > 16:
            continue
        sy, sx = np.where(out_labels == sid)
        for y, x in zip(sy.tolist(), sx.tolist()):
            nbs = [
                int(out_labels[y + dy, x + dx])
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= y + dy < h and 0 <= x + dx < w and int(out_labels[y + dy, x + dx]) != sid
            ]
            if not nbs:
                continue
            best_nb = min(nbs, key=lambda nb: float(np.sum((image_f[y, x] - seg_means[nb]) ** 2)))
            new_cost = float(np.sum((image_f[y, x] - seg_means[best_nb]) ** 2))
            if new_cost - costs[y, x] < params.beach_lambda_f and not would_change_topology(
                out_labels, y, x, best_nb
            ):
                out_labels[y, x] = best_nb

    # Flagged halo/shadow segment cleanup when anti-aliased
    if params.is_anti_aliased:
        for sid in range(n_segs):
            feats = extract_42_halo_features(image_f, out_labels, sid, seg_means)
            if classify_shadow_halo(feats, params.reduce_noise_order):
                sy, sx = np.where(out_labels == sid)
                for y, x in zip(sy.tolist(), sx.tolist()):
                    nbs = [
                        int(out_labels[y + dy, x + dx])
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= y + dy < h and 0 <= x + dx < w and int(out_labels[y + dy, x + dx]) != sid
                    ]
                    if nbs:
                        best_nb = min(nbs, key=lambda nb: float(np.sum((image_f[y, x] - seg_means[nb]) ** 2)))
                        if not would_change_topology(out_labels, y, x, best_nb):
                            out_labels[y, x] = best_nb

    return out_labels, seg_means, costs
