"""Step 2A: Field-guided marker-controlled watershed and wire-stroke extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, maximum_filter, watershed_ift

from kurva_core.fields.schema import UDF_TRUNCATION_PX


@dataclass(frozen=True, slots=True)
class WatershedResult:
    """Output of Stage 2A field-guided watershed and thin-stroke extraction."""

    labels: np.ndarray
    junction_nodes: list[tuple[float, float, str]]
    wire_polylines: list[list[tuple[float, float]]]


def _extract_junction_nodes(
    prob_c0: np.ndarray,
    prob_junc: np.ndarray,
    c0_thresh: float = 0.55,
    junc_thresh: float = 0.45,
) -> list[tuple[float, float, str]]:
    """Extract local-maximum C0 corners and degree>=3 junction anchors."""
    nodes: list[tuple[float, float, str]] = []
    j_max = (prob_junc >= junc_thresh) & (prob_junc >= maximum_filter(prob_junc, size=5))
    ys, xs = np.where(j_max)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nodes.append((float(x) + 0.5, float(y) + 0.5, "junc_deg3"))

    c_max = (prob_c0 >= c0_thresh) & (prob_c0 >= maximum_filter(prob_c0, size=5)) & (~j_max)
    cys, cxs = np.where(c_max)
    for y, x in zip(cys.tolist(), cxs.tolist()):
        nodes.append((float(x) + 0.5, float(y) + 0.5, "c0"))
    return nodes


def _trace_wire_polylines(
    usm: np.ndarray,
    alpha_edge: np.ndarray,
    udf: np.ndarray,
    basin_mask: np.ndarray,
) -> list[list[tuple[float, float]]]:
    """Trace open centerline polylines for thin strokes lacking an enclosed basin."""
    thin_mask = (usm >= 0.45) & (alpha_edge >= 0.35) & (udf <= 0.75) & (~basin_mask)
    if not np.any(thin_mask):
        return []

    comp_labels, num_comp = label(thin_mask, structure=np.ones((3, 3), dtype=np.int32))
    polylines: list[list[tuple[float, float]]] = []
    h, w = thin_mask.shape
    for cid in range(1, num_comp + 1):
        pts_yx = np.argwhere(comp_labels == cid)
        if pts_yx.shape[0] < 3:
            continue
        # Order pixels greedily along nearest neighbor from an endpoint
        coord_set = {(int(y), int(x)) for y, x in pts_yx}
        start = min(
            coord_set,
            key=lambda p: sum(
                (p[0] + dy, p[1] + dx) in coord_set
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dy, dx) != (0, 0)
            ),
        )
        ordered: list[tuple[float, float]] = []
        curr = start
        while coord_set:
            coord_set.remove(curr)
            ordered.append((float(curr[1]) + 0.5, float(curr[0]) + 0.5))
            cy, cx = curr
            nxt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    cand = (cy + dy, cx + dx)
                    if 0 <= cand[0] < h and 0 <= cand[1] < w and cand in coord_set:
                        nxt = cand
                        break
                if nxt is not None:
                    break
            if nxt is None:
                break
            curr = nxt
        if len(ordered) >= 3:
            polylines.append(ordered)
    return polylines


def run_field_guided_watershed(
    field: np.ndarray,
    basin_udf_thresh: float = 0.75,
) -> WatershedResult:
    """Run marker-controlled watershed on -U(x) with junction and wire extraction."""
    udf = field[..., 0].astype(np.float64)
    prob_c0 = field[..., 5].astype(np.float64)
    prob_junc = field[..., 6].astype(np.float64)
    usm = field[..., 8].astype(np.float64)
    alpha_edge = field[..., 9].astype(np.float64)

    # Interior seeds: pixels safely away from UDF=0 ridges
    seeds_mask = (udf >= basin_udf_thresh) & (alpha_edge < 0.35)
    if not np.any(seeds_mask):
        seeds_mask = udf >= 0.35

    markers, num_markers = label(seeds_mask)
    if num_markers == 0:
        markers = np.ones(udf.shape, dtype=np.int32)
        labels = markers
    else:
        # watershed_ift floods lowest cost first: invert UDF so interiors flood to ridges
        cost = np.clip((UDF_TRUNCATION_PX - udf) * 1000.0, 0.0, 65535.0).astype(np.uint16)
        labels = watershed_ift(cost, markers.astype(np.int32))
        labels = np.maximum(labels, 1).astype(np.int32)

    junctions = _extract_junction_nodes(prob_c0, prob_junc)
    wires = _trace_wire_polylines(usm, alpha_edge, udf, seeds_mask)
    return WatershedResult(labels=labels, junction_nodes=junctions, wire_polylines=wires)


__all__ = ["WatershedResult", "run_field_guided_watershed"]
