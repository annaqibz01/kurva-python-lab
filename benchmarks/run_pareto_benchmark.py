"""Pareto quality, topology, stage latency, and StageTokenCache benchmark runner."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kurva_core.color.signal import compute_edge_image, compute_signal_image, gaussian_blur_5x5
from kurva_core.color.spaces import downsample_nearest_center, flatten_alpha_background, to_premultiplied_rgba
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
from kurva_core.inference.oklab_quantizer import quantize_image_oklab
from kurva_core.inference.profile_presets import resolve_profile_config
from kurva_core.pipeline import PipelineConfig, StageTokenCache, vectorize_image
from kurva_core.serialize.containment import build_containment_dag
from kurva_core.serialize.svg_export import export_graph_svg
from kurva_core.topology.bezier_fitter import fit_region_beziers
from kurva_core.topology.curve_smoother import smooth_contours
from kurva_core.topology.dcel import trace_boundary_graph
from kurva_core.topology.subpixel_psf_renderer import run_subpixel_deblending
from kurva_core.topology.watershed import segment_pixels_potts

U8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class BenchmarkRow:
    preset: str
    mse: float
    psnr_db: float
    ssim: float
    self_x: int
    paths: int
    segments: int
    total_ms: float
    cache_speedup: float
    stage_ms: dict[str, float]


def _time_stages(img: U8Array, profile: str) -> dict[str, float]:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    _, premul_f = to_premultiplied_rgba(img)
    img_f = downsample_nearest_center(flatten_alpha_background(premul_f))
    blur_f = gaussian_blur_5x5(img_f)
    _ = compute_edge_image(img_f), compute_signal_image(img_f, blur_f)
    timings["S0"] = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    params = resolve_profile_config(profile_name=profile, quality=1)
    palette = quantize_image_oklab(img_f, cost_per_color=params.cost_per_color)
    timings["S1"] = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    pal_init = None if profile == "photo" else palette.labels
    labels = segment_pixels_potts(img_f, params, palette_labels=pal_init)
    timings["S2"] = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    clean_labels, seg_means, _ = run_subpixel_deblending(img_f, labels, params)
    timings["S3"] = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    graph = trace_boundary_graph(clean_labels, img_f, decimate=True)
    build_containment_dag(graph)
    timings["S4"] = (time.perf_counter() - t4) * 1000.0

    t5 = time.perf_counter()
    graph = smooth_contours(graph, img_f, clean_labels, seg_means, params)
    timings["S5"] = (time.perf_counter() - t5) * 1000.0

    t6 = time.perf_counter()
    curves = fit_region_beziers(graph, params)
    timings["S6"] = (time.perf_counter() - t6) * 1000.0

    t7 = time.perf_counter()
    build_containment_dag(graph)
    _ = export_graph_svg(graph, curves, hairline_seam=True)
    timings["S7"] = (time.perf_counter() - t7) * 1000.0
    return timings


def run_benchmark(quick: bool = False, output_dir: str | Path | None = None) -> list[BenchmarkRow]:
    size = 24 if quick else 40
    cases = [
        ("logo_non_aa", "logo_non_aa", make_logo_non_aa(size)),
        ("logo_aa", "logo_aa", make_logo_aa(size)),
        ("photo", "photo", make_photo_halo(size)),
    ]
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    rows: list[BenchmarkRow] = []
    for name, profile, img in cases:
        stage_ms = _time_stages(img, profile)
        cache = StageTokenCache()
        cfg_cold = PipelineConfig(profile=profile, quality=1)
        t_cold0 = time.perf_counter()
        res = vectorize_image(img, config=cfg_cold, cache=cache)
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        if out_path is not None:
            (out_path / f"{name}.svg").write_text(res.svg, encoding="utf-8")

        cfg_warm = PipelineConfig(profile=profile, quality=1, stat_thresh_final=0.8)
        t_warm0 = time.perf_counter()
        _ = vectorize_image(img, config=cfg_warm, cache=cache)
        warm_ms = max((time.perf_counter() - t_warm0) * 1000.0, 1e-4)

        ref_f = img.astype(np.float64) / 255.0
        rast_f = rasterize_svg_scanline(res.svg, img.shape[1], img.shape[0], supersample=2 if quick else 3)
        mse = compute_mse(ref_f, rast_f)
        psnr = compute_psnr(ref_f, rast_f)
        ssim = compute_ssim(ref_f, rast_f)
        self_x = count_self_intersections(res.curves)
        paths, segs = count_svg_primitives(res.svg)
        rows.append(
            BenchmarkRow(
                preset=name,
                mse=mse,
                psnr_db=psnr,
                ssim=ssim,
                self_x=self_x,
                paths=paths,
                segments=segs,
                total_ms=cold_ms,
                cache_speedup=cold_ms / warm_ms,
                stage_ms=stage_ms,
            )
        )
    if out_path is not None:
        (out_path / "summary.json").write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kurva Pareto quality & topology benchmark.")
    parser.add_argument("--quick", action="store_true", help="Run fast deterministic CI size.")
    parser.add_argument("--output-dir", default="benchmarks/output", help="Directory for SVG and JSON outputs.")
    args = parser.parse_args()

    rows = run_benchmark(quick=args.quick, output_dir=args.output_dir)
    header = (
        f"{'Preset':<14} {'MSE':>9} {'PSNR(dB)':>9} {'SSIM':>7} "
        f"{'SelfX':>6} {'Paths':>6} {'Segs':>6} {'Time(ms)':>9} {'CacheX':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.preset:<14} {r.mse:9.5f} {r.psnr_db:9.2f} {r.ssim:7.4f} "
            f"{r.self_x:6d} {r.paths:6d} {r.segments:6d} {r.total_ms:9.2f} {r.cache_speedup:7.2f}x"
        )
        stages = " ".join(f"{k}={v:.1f}" for k, v in r.stage_ms.items())
        print(f"  stages(ms): {stages}")


if __name__ == "__main__":
    main()
