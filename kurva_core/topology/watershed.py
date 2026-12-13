"""Stage 2 Segmenter & PixelSegmenter: QuadTree pre-segmentation, Potts merging, and topology guards."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray

from kurva_core.color.spaces import linear_rgb_to_oklab, srgb_to_linear
from kurva_core.inference.profile_presets import EngineParameters

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]


def quadtree_presegment(image_f: FloatArray, lambda_pre: float, max_block: int = 16) -> IntArray:
    """Recursively split image into uniform blocks up to max_block x max_block when variance <= lambda_pre."""
    h, w = image_f.shape[:2]
    labels = np.full((h, w), -1, dtype=np.int32)
    next_id = 0

    def split(y0: int, y1: int, x0: int, x1: int) -> None:
        nonlocal next_id
        bh, bw = y1 - y0, x1 - x0
        if bh <= 0 or bw <= 0:
            return
        if bh == 1 and bw == 1:
            labels[y0, x0] = next_id
            next_id += 1
            return
        patch = image_f[y0:y1, x0:x1]
        if bh <= max_block and bw <= max_block:
            var = float(np.sum(np.var(patch, axis=(0, 1))))
            if var <= lambda_pre:
                labels[y0:y1, x0:x1] = next_id
                next_id += 1
                return
        if bh >= bw and bh > 1:
            ym = y0 + bh // 2
            split(y0, ym, x0, x1)
            split(ym, y1, x0, x1)
        elif bw > 1:
            xm = x0 + bw // 2
            split(y0, y1, x0, xm)
            split(y0, y1, xm, x1)

    split(0, h, 0, w)
    return labels


def compute_merge_metric(
    s1: FloatArray,
    n1: int,
    s2: FloatArray,
    n2: int,
    size_penalty_weight: float = 0.0,
    size_penalty_power: float = 1.0,
) -> float:
    """Compute Potts merge cost delta_E(s1, s2) with optional size penalty."""
    n_tot = n1 + n2
    s_tot = s1 + s2
    ward = (
        float(np.dot(s1, s1)) / max(n1, 1)
        + float(np.dot(s2, s2)) / max(n2, 1)
        - float(np.dot(s_tot, s_tot)) / max(n_tot, 1)
    )
    if size_penalty_weight == 0.0:
        return ward
    p = size_penalty_power
    pen = size_penalty_weight * ((n1 ** -p) + (n2 ** -p) - (n_tot ** -p))
    return ward - pen


def would_change_topology(labels: IntArray, y: int, x: int, new_label: int) -> bool:
    """Check if changing (y, x) to new_label disconnects its 8-neighborhood."""
    h, w = labels.shape
    old_label = int(labels[y, x])
    if old_label == new_label:
        return False
    ring: list[bool] = []
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    for dy, dx in offsets:
        ny, nx = y + dy, x + dx
        ring.append(0 <= ny < h and 0 <= nx < w and int(labels[ny, nx]) == old_label)
    transitions = sum(1 for i in range(8) if ring[i] != ring[(i + 1) % 8])
    return transitions > 2


def swap_would_change_topology(labels: IntArray, y1: int, x1: int, y2: int, x2: int) -> bool:
    """Check if swapping labels at (y1, x1) and (y2, x2) alters local topology."""
    l1, l2 = int(labels[y1, x1]), int(labels[y2, x2])
    if l1 == l2:
        return False
    if would_change_topology(labels, y1, x1, l2):
        return True
    labels[y1, x1] = l2
    changed = would_change_topology(labels, y2, x2, l1)
    labels[y1, x1] = l1
    return changed


def _perform_diagonal_extrusions(labels: IntArray, image_oklab: FloatArray) -> None:
    """Break checkerboard diagonal corners when safe for topology."""
    h, w = labels.shape
    for y in range(h - 1):
        for x in range(w - 1):
            a, b = int(labels[y, x]), int(labels[y, x + 1])
            c, d = int(labels[y + 1, x]), int(labels[y + 1, x + 1])
            if a == d and b == c and a != b:
                diff_ad = float(np.sum((image_oklab[y, x] - image_oklab[y + 1, x + 1]) ** 2))
                diff_bc = float(np.sum((image_oklab[y, x + 1] - image_oklab[y + 1, x]) ** 2))
                if diff_bc < diff_ad and not would_change_topology(labels, y, x, b):
                    labels[y, x] = b


def segment_pixels_potts(
    image_f: FloatArray,
    params: EngineParameters,
    palette_labels: IntArray | None = None,
) -> IntArray:
    """Run Stage 2 QuadTree + geometric-lambda Potts merging + min_num_pixels + palette snapping."""
    h, w = image_f.shape[:2]
    rgb = np.clip(image_f[..., :3], 0.0, 1.0)
    oklab = linear_rgb_to_oklab(srgb_to_linear(rgb))

    labels = quadtree_presegment(oklab, params.lambda_pre) if palette_labels is None else palette_labels.copy()
    labels, sums, counts = _relabel_contiguous(labels, oklab)

    n_iter = max(1, params.max_iterations)
    rise = max(1e-6, n_iter * params.rise_fraction)
    ratio = max(1e-9, params.lambda_final / max(params.lambda_initial, 1e-12))
    gamma = math.exp(math.log(ratio) / rise)
    lam = params.lambda_initial

    parent = list(range(len(counts)))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    edges = _adjacent_pairs(labels)
    heap: list[tuple[float, int, int]] = []
    for u, v in edges:
        cost = compute_merge_metric(
            sums[u], counts[u], sums[v], counts[v], params.size_penalty_weight, params.size_penalty_power
        )
        heapq.heappush(heap, (cost, u, v))

    for it in range(n_iter):
        merged_any = False
        requeue: list[tuple[float, int, int]] = []
        while heap and heap[0][0] < lam:
            cost, u, v = heapq.heappop(heap)
            ru, rv = find(u), find(v)
            if ru == rv:
                continue
            cur_cost = compute_merge_metric(
                sums[ru], counts[ru], sums[rv], counts[rv], params.size_penalty_weight, params.size_penalty_power
            )
            if cur_cost >= lam:
                requeue.append((cur_cost, ru, rv))
                continue
            if counts[ru] < counts[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            sums[ru] = sums[ru] + sums[rv]
            counts[ru] += counts[rv]
            counts[rv] = 0
            merged_any = True
        for item in requeue:
            heapq.heappush(heap, item)
        lam = min(params.lambda_final, lam * gamma)
        if not merged_any and lam >= params.lambda_final:
            break

    lut = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    labels = lut[labels]
    labels, sums, counts = _relabel_contiguous(labels, oklab)

    if params.min_num_pixels > 0:
        labels = _enforce_min_pixels(labels, sums, counts, params.min_num_pixels)
        labels, sums, counts = _relabel_contiguous(labels, oklab)

    if params.use_over_seg_diag_extr:
        _perform_diagonal_extrusions(labels, oklab)

    if params.color_cluster_margin > 0.0:
        labels = _snap_small_segments(labels, sums, counts, params.color_cluster_margin)
        labels, _, _ = _relabel_contiguous(labels, oklab)

    return labels


def _relabel_contiguous(labels: IntArray, feat: FloatArray) -> tuple[IntArray, FloatArray, list[int]]:
    unique_ids, inv = np.unique(labels, return_inverse=True)
    n = len(unique_ids)
    relabeled = inv.reshape(labels.shape).astype(np.int32)
    flat_feat = feat.reshape(-1, feat.shape[-1])
    flat_lbl = relabeled.ravel()
    counts = np.bincount(flat_lbl, minlength=n).tolist()
    sums = np.zeros((n, feat.shape[-1]), dtype=np.float64)
    for c in range(feat.shape[-1]):
        sums[:, c] = np.bincount(flat_lbl, weights=flat_feat[:, c], minlength=n)
    return relabeled, sums, counts


def _adjacent_pairs(labels: IntArray) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    h_diff = labels[:, 1:] != labels[:, :-1]
    if np.any(h_diff):
        a = labels[:, :-1][h_diff]
        b = labels[:, 1:][h_diff]
        for u, v in zip(a.tolist(), b.tolist()):
            pairs.add((u, v) if u < v else (v, u))
    v_diff = labels[1:, :] != labels[:-1, :]
    if np.any(v_diff):
        a = labels[:-1, :][v_diff]
        b = labels[1:, :][v_diff]
        for u, v in zip(a.tolist(), b.tolist()):
            pairs.add((u, v) if u < v else (v, u))
    return pairs


def _enforce_min_pixels(labels: IntArray, sums: FloatArray, counts: list[int], min_px: int) -> IntArray:
    n = len(counts)
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in _adjacent_pairs(labels):
        adj[u].add(v)
        adj[v].add(u)
    lut = list(range(n))
    for i in range(n):
        if counts[i] >= min_px or not adj[i]:
            continue
        mean_i = sums[i] / max(counts[i], 1)
        best_nb = min(
            (nb for nb in adj[i] if lut[nb] != i),
            key=lambda nb: float(np.sum((mean_i - sums[lut[nb]] / max(counts[lut[nb]], 1)) ** 2)),
            default=-1,
        )
        if best_nb >= 0:
            lut[i] = lut[best_nb]
    return np.array(lut, dtype=np.int32)[labels]


def _snap_small_segments(labels: IntArray, sums: FloatArray, counts: list[int], margin: float) -> IntArray:
    large = [i for i, c in enumerate(counts) if c >= 10]
    if not large:
        return labels
    means = sums / np.maximum(np.array(counts, dtype=np.float64)[:, None], 1.0)
    lut = list(range(len(counts)))
    for i, c in enumerate(counts):
        if c >= 10:
            continue
        best_l = min(large, key=lambda j: float(np.linalg.norm(means[i] - means[j])))
        if float(np.linalg.norm(means[i] - means[best_l])) < margin:
            lut[i] = best_l
    return np.array(lut, dtype=np.int32)[labels]
