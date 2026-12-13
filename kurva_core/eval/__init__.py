"""Pareto quality, topology, and rasterization evaluation harness."""

from __future__ import annotations

from kurva_core.eval.datasets import make_logo_aa, make_logo_non_aa, make_photo_halo
from kurva_core.eval.metrics import (
    compute_mse,
    compute_psnr,
    compute_ssim,
    count_self_intersections,
    count_svg_primitives,
)
from kurva_core.eval.rasterize import rasterize_svg_scanline

__all__ = [
    "compute_mse",
    "compute_psnr",
    "compute_ssim",
    "count_self_intersections",
    "count_svg_primitives",
    "make_logo_aa",
    "make_logo_non_aa",
    "make_photo_halo",
    "rasterize_svg_scanline",
]
