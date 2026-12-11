"""Delta-E computation and side-by-side PNG heatmap rendering for A/B evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kurva_core.inference.oklab_refiner import compute_oklab_delta_e_map


def compute_delta_e_stats(
    target_srgb: np.ndarray, rendered_srgb: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Compute per-pixel Oklab Delta-E map, mean, and p95."""
    t_f = target_srgb.astype(np.float32) / 255.0
    r_f = rendered_srgb.astype(np.float32) / 255.0
    de_map = compute_oklab_delta_e_map(t_f, r_f)
    return de_map, float(np.mean(de_map)), float(np.percentile(de_map, 95))


def _colorize_error(de_map: np.ndarray, vmax: float) -> np.ndarray:
    """Map scalar error [0, vmax] to an RGB uint8 heatmap."""
    norm = np.clip(de_map / max(vmax, 1e-6), 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip((norm - 0.35) / 0.65, 0.0, 1.0)
    b = np.clip(0.5 - np.abs(norm - 0.25) * 2.0, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _colorize_diff(baseline_de: np.ndarray, hybrid_de: np.ndarray, vmax: float) -> np.ndarray:
    """Map (baseline - hybrid) Delta-E: green where improved, red where worse."""
    diff = np.clip((baseline_de - hybrid_de) / max(vmax, 1e-6), -1.0, 1.0)
    r = np.clip(-diff, 0.0, 1.0)
    g = np.clip(diff, 0.0, 1.0)
    b = np.full_like(diff, 0.1)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def save_delta_e_comparison(
    baseline_de: np.ndarray, hybrid_de: np.ndarray, out_path: Path
) -> None:
    """Save side-by-side Oklab Delta-E comparison PNG without matplotlib."""
    vmax = float(max(np.percentile(baseline_de, 99), np.percentile(hybrid_de, 99), 1e-3))
    p_base = _colorize_error(baseline_de, vmax)
    p_hyb = _colorize_error(hybrid_de, vmax)
    p_diff = _colorize_diff(baseline_de, hybrid_de, vmax)

    h, w = baseline_de.shape
    pad = 8
    header_h = 24
    canvas = Image.new("RGB", (w * 3 + pad * 2, h + header_h), (20, 20, 20))
    canvas.paste(Image.fromarray(p_base), (0, header_h))
    canvas.paste(Image.fromarray(p_hyb), (w + pad, header_h))
    canvas.paste(Image.fromarray(p_diff), (w * 2 + pad * 2, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), "Baseline DeltaE", fill=(230, 230, 230))
    draw.text((w + pad + 4, 5), "Hybrid v3 DeltaE", fill=(230, 230, 230))
    draw.text((w * 2 + pad * 2 + 4, 5), "Diff (Green=Improved)", fill=(230, 230, 230))
    canvas.save(out_path)
