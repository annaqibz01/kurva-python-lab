"""Unit tests for kurva_robust Shewchuk predicates, snapping, and watertight DCEL."""

from __future__ import annotations

import numpy as np

from kurva_core.color import preprocess_dual_space
from kurva_core.fields.pure_geometry import PureGeometryProvider
from kurva_core.topology import (
    DCEL,
    build_dcel,
    build_merged_regions,
    incircle,
    orient2d,
    run_field_guided_watershed,
    snap_point,
)


def test_shewchuk_predicates_exact_near_collinear() -> None:
    """Verify kurva_robust orient2d and incircle on near-collinear and cocircular points."""
    assert orient2d(0.0, 0.0, 1.0, 0.0, 0.0, 1.0) > 0.0
    assert orient2d(0.0, 0.0, 0.0, 1.0, 1.0, 0.0) < 0.0
    assert orient2d(0.0, 0.0, 1.0, 1.0, 2.0, 2.0) == 0.0

    # Near-collinear perturbation where naive float arithmetic can fail
    eps = 1e-15
    assert orient2d(0.5, 0.5, 1.5, 1.5, 2.5, 2.5 + eps) > 0.0
    assert orient2d(0.5, 0.5, 1.5, 1.5, 2.5, 2.5 - eps) < 0.0

    # Unit circle: (1,0), (0,1), (-1,0) -> (0,0) inside, (2,0) outside, (0,-1) cocircular
    assert incircle(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0) > 0.0
    assert incircle(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 2.0, 0.0) < 0.0
    assert incircle(1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0) == 0.0


def test_subpixel_grid_snapping() -> None:
    """Verify 1/256 px fixed-point rational grid snapping."""
    sx, sy = snap_point(12.345678, 98.765432)
    assert sx * 256.0 == float(int(round(12.345678 * 256.0)))
    assert sy * 256.0 == float(int(round(98.765432 * 256.0)))


def test_dcel_deterministic_hash_tx_junction_and_wires() -> None:
    """Verify deterministic SHA-256 DCEL hash, V_lock T/X junctions, and wire edges."""
    img = np.full((64, 64, 3), 240, dtype=np.uint8)
    # T-junction: left half blue, right-top red, right-bottom green
    img[:, :32] = [30, 80, 200]
    img[:32, 32:] = [210, 40, 40]
    img[32:, 32:] = [40, 180, 70]

    dual = preprocess_dual_space(img)
    field = PureGeometryProvider().compute(img, dual.linear_rgb, dual.oklab, 2.2, 0.0, 0.0)
    ws = run_field_guided_watershed(field)
    merged = build_merged_regions(ws.labels, dual.oklab, tau_merge=0.04)
    wire = [(5.0, 5.0), (10.0, 5.0), (15.0, 5.0)]

    dcel_a = build_dcel(merged, junction_nodes=ws.junction_nodes, wire_polylines=[wire])
    dcel_b = build_dcel(merged, junction_nodes=ws.junction_nodes, wire_polylines=[wire])

    assert dcel_a.topology_hash() == dcel_b.topology_hash()
    assert len(dcel_a.faces) >= 4  # exterior + 3 regions
    assert any(v.locked for v in dcel_a.vertices.values())

    wire_hes = [he for he in dcel_a.half_edges.values() if he.is_wire]
    assert len(wire_hes) == 2
    assert all(he.face == 0 for he in wire_hes)

    for fid, face in dcel_a.faces.items():
        if not face.is_exterior and face.outer_he >= 0:
            assert dcel_a.validate_face_ccw(fid)


def test_dcel_manual_ccw_validation() -> None:
    """Verify manual DCEL construction passes CCW orient2d validation."""
    dcel = DCEL()
    from kurva_core.topology.dcel import Face

    dcel.faces[0] = Face(fid=0, is_exterior=True)
    dcel.faces[1] = Face(fid=1, is_exterior=False, area=100.0)
    pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hes = []
    for i in range(4):
        hf, _ = dcel.add_edge_pair([pts[i], pts[(i + 1) % 4]], face_left=1, face_right=0)
        hes.append(hf)
    for i in range(4):
        hes[i].next_he = hes[(i + 1) % 4].hid
        hes[(i + 1) % 4].prev_he = hes[i].hid
    dcel.faces[1].outer_he = hes[0].hid
    assert dcel.validate_face_ccw(1)
