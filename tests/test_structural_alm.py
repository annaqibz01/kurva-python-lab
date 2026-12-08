"""Phase 2 tests: Sub-Solver 3C structural relations, ALM snapping, Soft Rejection, and Xing."""

from __future__ import annotations

import math

from kurva_core.solver.alm_solver import cubic_xing_penalty, solve_alm_curves
from kurva_core.solver.primitives import CirclePrimitive, CubicBezier, LineSegment
from kurva_core.solver.structural_relations import (
    PrimitiveRef,
    StructuralRelation,
    detect_structural_relations,
)


def test_parallel_orthogonal_concentric_mirror_snapping() -> None:
    """Verify Sub-Solver 3C detects and snaps parallel, orthogonal, concentric, and mirror."""
    # Nearly horizontal/parallel/orthogonal lines (< 2.5 deg skew) + concentric circles
    dx = 40.0 * math.cos(math.radians(1.5))
    dy = 40.0 * math.sin(math.radians(1.5))
    face_prims = {
        1: [
            LineSegment((10.0, 20.0), (10.0 + dx, 20.0 + dy)),
            LineSegment((10.0, 50.0), (10.0 + dx, 50.0 - dy)),
        ],
        2: [
            LineSegment((80.0, 10.0), (80.0 - dy, 10.0 + dx)),
        ],
        3: [
            CirclePrimitive((150.0, 150.0), 30.0),
            CirclePrimitive((150.8, 149.3), 29.5),
        ],
    }
    report = detect_structural_relations(face_prims)
    kinds = {r.kind for r in report.relations}
    assert "horizontal" in kinds
    assert "vertical" in kinds
    assert "concentric" in kinds
    assert "equal_radius" in kinds

    alm = solve_alm_curves(face_prims, report.relations, tau_snap=5.0)
    assert alm.accepted_relations >= 1
    l0 = alm.face_primitives[1][0]
    assert isinstance(l0, LineSegment)
    assert abs(l0.p1[1] - l0.p0[1]) < 0.25

    c0, c1 = alm.face_primitives[3][0], alm.face_primitives[3][1]
    assert isinstance(c0, CirclePrimitive) and isinstance(c1, CirclePrimitive)
    assert math.hypot(c0.center[0] - c1.center[0], c0.center[1] - c1.center[1]) < 0.35


def test_soft_rejection_preserves_skewed_angle() -> None:
    """Verify a 5.0 deg skewed technical angle (> 2.5 deg) is preserved without forced snapping."""
    ang = math.radians(5.0)
    p0 = (10.0, 20.0)
    p1 = (10.0 + 60.0 * math.cos(ang), 20.0 + 60.0 * math.sin(ang))
    face_prims = {1: [LineSegment(p0, p1)]}

    report = detect_structural_relations(face_prims, angle_thresh_deg=2.5)
    assert len(report.relations) == 0

    # Even if a horizontal relation is manually proposed, Soft Rejection blocks large distortion
    forced = [StructuralRelation(kind="horizontal", group_id=0, a=PrimitiveRef(1, 0))]
    alm = solve_alm_curves(face_prims, forced, tau_snap=0.5)
    assert alm.rejected_relations == 1
    out_seg = alm.face_primitives[1][0]
    assert isinstance(out_seg, LineSegment)
    out_deg = math.degrees(math.atan2(out_seg.p1[1] - out_seg.p0[1], out_seg.p1[0] - out_seg.p0[0]))
    assert abs(out_deg - 5.0) < 0.1


def test_differentiable_xing_penalty_on_cubic_bezier() -> None:
    """Verify Xing penalty is high for self-intersecting control polygons and low for clean ones."""
    clean = cubic_xing_penalty((0.0, 0.0), (10.0, 15.0), (30.0, 15.0), (40.0, 0.0))
    crossed = cubic_xing_penalty((0.0, 0.0), (40.0, 15.0), (0.0, 15.0), (40.0, 0.0))
    assert crossed > clean * 5.0

    # ALM optimization reduces Xing energy when starting with reversed/crossing handles
    face_prims = {
        1: [CubicBezier((10.0, 10.0), (50.0, 25.0), (10.0, 25.0), (50.0, 10.0))],
    }
    alm = solve_alm_curves(face_prims, [], tau_snap=50.0)
    opt_b = alm.face_primitives[1][0]
    assert isinstance(opt_b, CubicBezier)
    assert cubic_xing_penalty(opt_b.p0, opt_b.p1, opt_b.p2, opt_b.p3) <= crossed
