"""Integration and audit tests for Kurva v3.1 pipeline, Rust kernels, and Pareto eval harness."""

from __future__ import annotations

import json
import time
from pathlib import Path

import kurva_robust
import numpy as np

from kurva_core.eval import (
    compute_mse,
    compute_psnr,
    compute_ssim,
    count_self_intersections,
    count_svg_primitives,
    make_logo_aa,
    make_logo_non_aa,
    make_photo_halo,
    rasterize_svg_scanline,
)
from kurva_core.inference.profile_presets import get_profile_preset
from kurva_core.pipeline import PipelineConfig, StageTokenCache, vectorize_image
from kurva_core.serialize.containment import build_containment_dag
from kurva_core.serialize.svg_export import export_graph_svg
from kurva_core.topology.bezier_fitter import CubicBezierSegment
from kurva_core.topology.curve_smoother import smooth_contours
from kurva_core.topology.dcel import BoundaryGraph, trace_boundary_graph
from kurva_core.topology.regions import ContourElement, Node, Region


def test_preset1_logo_non_aa_topology_and_selfx() -> None:
    """Preset 1 (Logo Non-AA): low segment count, SelfX == 0, and high PSNR."""
    img = make_logo_non_aa(24)
    res = vectorize_image(img, config=PipelineConfig(profile="logo_non_aa", quality=1))
    assert count_self_intersections(res.curves) == 0
    paths, segs = count_svg_primitives(res.svg)
    assert paths >= 2
    assert segs > 0
    ref_f = img.astype(np.float64) / 255.0
    rast = rasterize_svg_scanline(res.svg, 24, 24, supersample=2)
    assert compute_psnr(ref_f, rast) > 15.0


def test_preset2_logo_aa_compound_hole_and_hairline() -> None:
    """Preset 2 (Logo AA): hairline seam, compound hole fill-rule, high PSNR/SSIM, and fast Rust CG."""
    img = make_logo_aa(24)
    t0 = time.perf_counter()
    res = vectorize_image(img, config=PipelineConfig(profile="logo_aa", quality=1))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 2500.0
    assert 'stroke-width="0.09375"' in res.svg
    assert 'fill-rule="evenodd"' in res.svg
    assert count_self_intersections(res.curves) == 0
    ref_f = img.astype(np.float64) / 255.0
    rast = rasterize_svg_scanline(res.svg, 24, 24, supersample=2)
    assert compute_ssim(ref_f, rast) > 0.88
    assert compute_psnr(ref_f, rast) > 24.0


def test_preset3_photo_halo_bounded_mse() -> None:
    """Preset 3 (Photo): calibrated Potts merging preserves tonal regions with SelfX == 0."""
    img = make_photo_halo(24)
    res = vectorize_image(img, config=PipelineConfig(profile="photo", quality=1))
    paths, _ = count_svg_primitives(res.svg)
    assert paths >= 6
    assert count_self_intersections(res.curves) == 0
    ref_f = img.astype(np.float64) / 255.0
    rast = rasterize_svg_scanline(res.svg, 24, 24, supersample=2)
    assert compute_mse(ref_f, rast) < 0.02
    assert compute_ssim(ref_f, rast) > 0.45


def test_benchmark_svg_export_outputs(tmp_path: Path) -> None:
    """Verify Pareto benchmark writes valid SVG and summary.json artifacts."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_pareto_benchmark",
        Path(__file__).resolve().parents[1] / "benchmarks" / "run_pareto_benchmark.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    rows = mod.run_benchmark(quick=True, output_dir=tmp_path)
    assert len(rows) == 3
    for name in ("logo_non_aa", "logo_aa", "photo"):
        svg_path = tmp_path / f"{name}.svg"
        assert svg_path.exists()
        assert "<svg" in svg_path.read_text(encoding="utf-8")
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 3


def test_rust_simplex_qp_degenerate_and_shoelace_cw() -> None:
    """Verify Rust simplex_qp for identical/collinear colors and CW Shoelace coverage."""
    for m in (1, 2, 3, 6, 9):
        cols = [[0.25, 0.5, 0.75, 1.0] for _ in range(m)]
        w = kurva_robust.simplex_qp_solve([0.25, 0.5, 0.75, 1.0], cols)
        assert len(w) == m
        assert abs(sum(w) - 1.0) < 1e-9
        assert all(val >= 0.0 for val in w)

    # Identical E_gen for CCW vs CW square in [0, 2] x [0, 2]
    orig = [1.0] * (2 * 2 * 4)
    ccw = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    cw = [(0.5, 0.5), (0.5, 1.5), (1.5, 1.5), (1.5, 0.5)]
    r_ccw, e_ccw, _ = kurva_robust.rasterize_shoelace_e_gen(2, 2, orig, ccw, [[0, 1, 2, 3]], [[1.0, 1.0, 1.0, 1.0]])
    r_cw, e_cw, _ = kurva_robust.rasterize_shoelace_e_gen(2, 2, orig, cw, [[0, 1, 2, 3]], [[1.0, 1.0, 1.0, 1.0]])
    assert abs(e_ccw - e_cw) < 1e-12
    assert np.allclose(r_ccw, r_cw, atol=1e-12)


def test_cg_smoothing_reduces_e_gen() -> None:
    """Verify 3-phase CG contour smoothing reduces GenerativeModel E_gen on a shifted boundary."""
    h, w = 12, 12
    img_f = np.ones((h, w, 4), dtype=np.float64)
    img_f[:, 6:, :3] = 0.0
    img_f[:, 5, :3] = 0.5  # Anti-aliased column at x=5..6
    labels = np.zeros((h, w), dtype=np.int32)
    labels[:, 6:] = 1
    seg_means = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

    graph = trace_boundary_graph(labels, img_f, decimate=False)
    orig_flat = img_f.reshape(-1).tolist()
    loops = [[ce.node_idx for ce in r.contour_elements] for r in graph.regions if len(r.contour_elements) >= 3]
    cols = [list(r.rgba_f) for r in graph.regions if len(r.contour_elements) >= 3]

    nodes_before = [(nd.x, nd.y) for nd in graph.nodes]
    _, e_before, _ = kurva_robust.rasterize_shoelace_e_gen(w, h, orig_flat, nodes_before, loops, cols)

    params = get_profile_preset("logo_aa", 1)
    smooth_contours(graph, img_f, labels, seg_means, params)
    nodes_after = [(nd.x, nd.y) for nd in graph.nodes]
    _, e_after, _ = kurva_robust.rasterize_shoelace_e_gen(w, h, orig_flat, nodes_after, loops, cols)
    assert e_after <= e_before + 1e-6


def test_degenerate_1x1_solid_and_cache_hits() -> None:
    """Verify 1x1, solid-color images, and StageTokenCache upstream reuse."""
    one = np.array([[[120, 40, 200, 255]]], dtype=np.uint8)
    res1 = vectorize_image(one)
    assert "<svg" in res1.svg

    solid = np.full((10, 10, 4), [30, 180, 90, 255], dtype=np.uint8)
    res_solid = vectorize_image(solid)
    assert "<svg" in res_solid.svg

    img = make_logo_non_aa(20)
    cache = StageTokenCache()
    r1 = vectorize_image(img, config=PipelineConfig(profile="logo_non_aa", quality=1), cache=cache)
    assert cache.hits == 0
    r2 = vectorize_image(img, config=PipelineConfig(profile="logo_non_aa", quality=1, stat_thresh_final=0.8), cache=cache)
    assert cache.hits >= 4
    assert r1.labels is r2.labels
    assert r1.graph is r2.graph


def test_nested_2level_hole_containment_and_svg() -> None:
    """Verify 2-level nested containment (outer -> hole -> island) emits compound evenodd paths."""
    def make_square(x0: float, y0: float, x1: float, y1: float, base_idx: int) -> tuple[list[Node], list[ContourElement]]:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        nodes = [Node(x=px, y=py, init_x=px, init_y=py, index=base_idx + i) for i, (px, py) in enumerate(pts)]
        ces = [ContourElement(node_idx=base_idx + i, adjacent_region_idx=-1) for i in range(4)]
        return nodes, ces

    n0, c0 = make_square(0.0, 0.0, 10.0, 10.0, 0)
    n1, c1 = make_square(2.0, 2.0, 8.0, 8.0, 4)
    n2, c2 = make_square(4.0, 4.0, 6.0, 6.0, 8)
    r0 = Region(region_id=0, palette_index=0, rgba_u8=(20, 20, 20, 255), rgba_f=(20/255, 20/255, 20/255, 1.0), area=100.0, contour_elements=c0)
    r1 = Region(region_id=1, palette_index=1, rgba_u8=(255, 255, 255, 255), rgba_f=(1.0, 1.0, 1.0, 1.0), area=36.0, contour_elements=c1)
    r2 = Region(region_id=2, palette_index=2, rgba_u8=(200, 30, 30, 255), rgba_f=(200/255, 30/255, 30/255, 1.0), area=4.0, contour_elements=c2)
    graph = BoundaryGraph(width=10, height=10, nodes=n0 + n1 + n2, regions=[r0, r1, r2])

    dag = build_containment_dag(graph)
    assert dag[0] == [1]
    assert dag[1] == [2]
    assert r1.parent_region_id == 0
    assert r2.parent_region_id == 1

    def sq_segs(pts: list[tuple[float, float]]) -> list[CubicBezierSegment]:
        out: list[CubicBezierSegment] = []
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            out.append(CubicBezierSegment(a, a, b, b, smooth_join_next=False))
        return out

    curves = {
        0: sq_segs([(0, 0), (10, 0), (10, 10), (0, 10)]),
        1: sq_segs([(2, 2), (8, 2), (8, 8), (2, 8)]),
        2: sq_segs([(4, 4), (6, 4), (6, 6), (4, 6)]),
    }
    svg = export_graph_svg(graph, curves)
    assert 'fill-rule="evenodd"' in svg
    rast = rasterize_svg_scanline(svg, 10, 10, supersample=2)
    # Center (5, 5) should be island red (~200, 30, 30), ring (3, 3) white, outer (1, 1) dark
    assert rast[5, 5, 0] > 0.7 and rast[5, 5, 1] < 0.2
    assert rast[3, 3, 0] > 0.9 and rast[3, 3, 1] > 0.9
    assert rast[1, 1, 0] < 0.2
