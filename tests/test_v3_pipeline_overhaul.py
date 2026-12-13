"""Comprehensive unit and integration tests for the Kurva v3 pipeline overhaul."""

from __future__ import annotations

import kurva_robust
import numpy as np

from kurva_core.color.signal import compute_edge_image, compute_signal_image, gaussian_blur_5x5
from kurva_core.color.spaces import downsample_nearest_center, flatten_alpha_background, to_premultiplied_rgba
from kurva_core.inference.oklab_quantizer import quantize_image_oklab
from kurva_core.inference.profile_presets import PRESET_NAMES, apply_custom_sliders, get_preset_by_index
from kurva_core.inference.profile_router import SmartProfileRouter, extract_20_profile_features
from kurva_core.pipeline import PipelineConfig, StageTokenCache, vectorize_image
from kurva_core.topology.dcel import pattern_match, trace_boundary_graph
from kurva_core.topology.subpixel_psf_renderer import extract_42_halo_features, run_subpixel_deblending
from kurva_core.topology.watershed import segment_pixels_potts, swap_would_change_topology, would_change_topology


def test_stage0_premul_flatten_downsample_and_signals() -> None:
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[:, :, 0] = 200
    rgba[:, :, 3] = 128
    pre_u8, pre_f = to_premultiplied_rgba(rgba)
    assert pre_u8[0, 0, 0] == (200 * 128) // 255
    flat = flatten_alpha_background(pre_f, bg_rgb=(1.0, 1.0, 1.0))
    assert np.allclose(flat[..., 3], 1.0)
    assert np.all(flat[..., 0] > pre_f[..., 0])

    large = np.zeros((500, 500, 4), dtype=np.float64)
    down = downsample_nearest_center(large)
    assert down.shape[0] * down.shape[1] <= 155_000

    blur = gaussian_blur_5x5(flat)
    assert blur.shape == flat.shape
    edge = compute_edge_image(flat)
    sig = compute_signal_image(flat, blur)
    assert edge.edge_map_u8.shape == (16, 16)
    assert sig.map1.shape == (16, 16) and sig.map2.shape == (16, 16)


def test_stage1_presets_sliders_router_and_palette() -> None:
    assert len(PRESET_NAMES) == 10
    assert get_preset_by_index(0).name == "EP_CLASSIFY"
    assert get_preset_by_index(5).name == "EP_LOGO_MED_AA"
    custom = apply_custom_sliders(s1_detail=1.0, s2_smoothness=1.0, is_anti_aliased=True)
    assert abs(custom.lambda_pre - 0.05) < 1e-9
    assert abs(custom.stat_thresh_final - 0.1) < 1e-9

    img = np.zeros((24, 24, 4), dtype=np.float64)
    img[..., 3] = 1.0
    img[:, :12, 0] = 1.0
    img[:, 12:, 2] = 1.0
    feats = extract_20_profile_features(img)
    assert len(feats) == 20
    routed = SmartProfileRouter().route(img)
    assert routed.profile in ("logo", "logo_aa", "photo")

    pal = quantize_image_oklab(img)
    assert 2 <= pal.k <= 12
    assert len(pal.features_62) == 62


def test_stage2_and_stage4_potts_topology_and_staircase_decimation() -> None:
    labels = np.array(
        [
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.int32,
    )
    assert not would_change_topology(labels, 0, 2, 1)
    assert isinstance(swap_would_change_topology(labels, 0, 2, 0, 3), bool)

    img = np.ones((16, 16, 4), dtype=np.float64)
    img[4:12, 4:12, :3] = [0.1, 0.2, 0.8]
    params = get_preset_by_index(2)
    seg = segment_pixels_potts(img, params)
    assert seg.shape == (16, 16)
    graph = trace_boundary_graph(seg, img, decimate=True)
    assert len(graph.regions) >= 2
    assert pattern_match("000001", 0) == (5, "100100")


def test_rust_simplex_qp_and_shoelace_rasterizer() -> None:
    w1 = kurva_robust.simplex_qp_solve([0.3, 0.4, 0.5, 1.0], [[0.9, 0.1, 0.1, 1.0]])
    assert abs(w1[0] - 1.0) < 1e-12

    w2 = kurva_robust.simplex_qp_solve([0.5, 0.5, 0.5, 1.0], [[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    assert abs(sum(w2) - 1.0) < 1e-9

    cols = [[float(i == j) for j in range(3)] + [1.0] for i in range(3)]
    cols.append([0.5, 0.5, 0.0, 1.0])
    w4 = kurva_robust.simplex_qp_solve([0.4, 0.4, 0.1, 1.0], cols)
    assert abs(sum(w4) - 1.0) < 1e-9
    assert all(v >= 0.0 for v in w4)

    orig = [0.0] * (2 * 2 * 4)
    nodes = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    render, e_gen, grads = kurva_robust.rasterize_shoelace_e_gen(
        2, 2, orig, nodes, [[0, 1, 2, 3]], [[1.0, 0.0, 0.0, 1.0]]
    )
    assert abs(render[0] - 1.0) < 1e-12
    assert abs(e_gen - 1.0) < 1e-12  # 0.5 * (1^2 + 1^2) = 1.0
    assert len(grads) == 4


def test_stage3_deblending_and_42f_halo() -> None:
    img = np.ones((12, 12, 4), dtype=np.float64)
    img[4:8, 4:8, :3] = [0.0, 0.0, 0.0]
    img[3, 4:8, :3] = [0.5, 0.5, 0.5]
    labels = np.zeros((12, 12), dtype=np.int32)
    labels[4:8, 4:8] = 1
    labels[3, 4:8] = 2
    params = get_preset_by_index(5)
    clean, means, _ = run_subpixel_deblending(img, labels, params)
    feats = extract_42_halo_features(img, labels, 2, means)
    assert len(feats) == 42
    assert clean.shape == (12, 12)


def test_e2e_sharp_logo_compound_ring_noisy_photo_and_cache() -> None:
    # 1. Sharp non-AA logo
    logo = np.ones((24, 24, 4), dtype=np.uint8) * 255
    logo[6:18, 6:18, :3] = [20, 40, 200]
    res_logo = vectorize_image(logo, PipelineConfig(profile="logo", quality=1))
    assert "<svg" in res_logo.svg and 'viewBox="0 0 24 24"' in res_logo.svg
    assert 'stroke-width="0.09375"' in res_logo.svg

    # 2. Anti-aliased compound "O" ring (hole inside outer ring)
    yy, xx = np.mgrid[0:32, 0:32]
    dist = np.hypot(xx - 15.5, yy - 15.5)
    ring_alpha = np.clip(1.0 - np.abs(dist - 8.0) / 3.0, 0.0, 1.0)
    ring = np.ones((32, 32, 4), dtype=np.float64)
    ring[..., 0] = 1.0 - 0.8 * ring_alpha
    ring[..., 1] = 1.0 - 0.9 * ring_alpha
    ring[..., 2] = 1.0 - 0.2 * ring_alpha
    res_aa = vectorize_image(ring, PipelineConfig(profile="logo_aa", quality=1))
    assert any(r.child_regions for r in res_aa.graph.regions)
    assert 'fill-rule="evenodd"' in res_aa.svg

    # 3. Noisy/blurry photo gradient
    rng = np.random.default_rng(7)
    grad = np.zeros((24, 24, 4), dtype=np.float64)
    grad[..., 0] = np.linspace(0.0, 1.0, 24)[None, :]
    grad[..., 1] = np.linspace(0.0, 1.0, 24)[:, None]
    grad[..., 2] = 0.4
    grad[..., :3] = np.clip(grad[..., :3] + rng.normal(0.0, 0.03, (24, 24, 3)), 0.0, 1.0)
    grad[..., 3] = 1.0
    res_photo = vectorize_image(grad, PipelineConfig(profile="photo", quality=0))
    assert "<path" in res_photo.svg

    # 4. TokenCache reuse on downstream Bezier slider tweak
    cache = StageTokenCache()
    _ = vectorize_image(logo, PipelineConfig(custom_s1=6.0, custom_s2=4.0), cache=cache)
    _ = vectorize_image(logo, PipelineConfig(custom_s1=6.0, custom_s2=8.0), cache=cache)
    assert cache.hits >= 1
