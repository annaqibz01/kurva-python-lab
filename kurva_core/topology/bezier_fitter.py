"""Stage 6 BezierFitter: Fragment chain splitting, DP fitting, and smooth-join tangent continuity."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kurva_core.inference.profile_presets import EngineParameters
from kurva_core.solver.mdl_dp import merge_and_swap_with_bps
from kurva_core.topology.dcel import BoundaryGraph
from kurva_core.topology.regions import CE_FLAG_PUNCTURED, CurveReference


@dataclass
class CubicBezierSegment:
    """Fitted cubic Bezier curve segment with smooth-join continuity flag."""

    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    p3: tuple[float, float]
    smooth_join_next: bool = True


def _enforce_smooth_tangents(segs: list[CubicBezierSegment], weight: float = 0.5) -> None:
    """Align unit tangents across non-punctured smooth joins."""
    m = len(segs)
    if m < 2:
        return
    for i in range(m):
        if not segs[i].smooth_join_next:
            continue
        s_a = segs[i]
        s_b = segs[(i + 1) % m]
        t_in = (s_a.p3[0] - s_a.p2[0], s_a.p3[1] - s_a.p2[1])
        t_out = (s_b.p1[0] - s_b.p0[0], s_b.p1[1] - s_b.p0[1])
        l_in = math.hypot(t_in[0], t_in[1])
        l_out = math.hypot(t_out[0], t_out[1])
        if l_in < 1e-6 or l_out < 1e-6:
            continue
        u_in = (t_in[0] / l_in, t_in[1] / l_in)
        u_out = (t_out[0] / l_out, t_out[1] / l_out)
        avg = (u_in[0] + u_out[0], u_in[1] + u_out[1])
        l_avg = math.hypot(avg[0], avg[1])
        if l_avg < 1e-6:
            continue
        u_avg = (avg[0] / l_avg, avg[1] / l_avg)
        b_in = ((1.0 - weight) * u_in[0] + weight * u_avg[0], (1.0 - weight) * u_in[1] + weight * u_avg[1])
        b_out = ((1.0 - weight) * u_out[0] + weight * u_avg[0], (1.0 - weight) * u_out[1] + weight * u_avg[1])
        lb_in = max(math.hypot(b_in[0], b_in[1]), 1e-12)
        lb_out = max(math.hypot(b_out[0], b_out[1]), 1e-12)
        blend_in = (b_in[0] / lb_in, b_in[1] / lb_in)
        blend_out = (b_out[0] / lb_out, b_out[1] / lb_out)
        s_a.p2 = (s_a.p3[0] - l_in * blend_in[0], s_a.p3[1] - l_in * blend_in[1])
        s_b.p1 = (s_b.p0[0] + l_out * blend_out[0], s_b.p0[1] + l_out * blend_out[1])


def fit_region_beziers(
    graph: BoundaryGraph,
    params: EngineParameters,
) -> dict[int, list[CubicBezierSegment]]:
    """Fit cubic Bezier chains for every Region in BoundaryGraph."""
    curves_by_region: dict[int, list[CubicBezierSegment]] = {}
    curve_counter = 0

    for reg in graph.regions:
        ces = reg.contour_elements
        m = len(ces)
        if m < 3:
            continue
        pts = np.array([(graph.nodes[ce.node_idx].x, graph.nodes[ce.node_idx].y) for ce in ces], dtype=np.float64)
        pinned = [
            graph.nodes[ce.node_idx].is_branch_or_punctured or (ce.flags & CE_FLAG_PUNCTURED) != 0
            for ce in ces
        ]
        bps = [i for i, pin in enumerate(pinned) if pin]
        if len(bps) < 2:
            step = max(1, m // 4)
            bps = sorted(set(bps + list(range(0, m, step))))

        raw_segs, final_bps = merge_and_swap_with_bps(
            pts,
            bps,
            pinned,
            params.stat_thresh_initial,
            params.stat_thresh_final,
            params.bezier_max_iterations,
            is_closed=True,
        )
        segs = [CubicBezierSegment(p0=s[0], p1=s[1], p2=s[2], p3=s[3], smooth_join_next=s[4]) for s in raw_segs]
        _enforce_smooth_tangents(segs)
        curves_by_region[reg.region_id] = segs

        reg.curve_refs = []
        for idx, _seg in enumerate(segs):
            ce_a = final_bps[idx % len(final_bps)]
            ce_b = final_bps[(idx + 1) % len(final_bps)]
            reg.curve_refs.append(
                CurveReference(
                    curve_idx=curve_counter,
                    curve_type=0,
                    neighbor_region_id=ces[ce_a].adjacent_region_idx,
                    owner=reg.region_id,
                    ce_a=ce_a,
                    ce_b=ce_b,
                )
            )
            curve_counter += 1

    return curves_by_region
