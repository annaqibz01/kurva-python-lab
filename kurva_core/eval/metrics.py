"""Quality and topological validity metrics (MSE, PSNR, SSIM, SelfX, primitive counts)."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter

from kurva_core.topology.bezier_fitter import CubicBezierSegment

FloatArray = NDArray[np.float64]


def compute_mse(ref: FloatArray, test: FloatArray) -> float:
    """Compute Mean Squared Error across RGBA channels in [0, 1]."""
    diff = np.asarray(ref, dtype=np.float64) - np.asarray(test, dtype=np.float64)
    return float(np.mean(diff * diff))


def compute_psnr(ref: FloatArray, test: FloatArray, max_val: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio in dB."""
    mse = compute_mse(ref, test)
    if mse <= 1e-15:
        return 100.0
    return float(10.0 * math.log10((max_val * max_val) / mse))


def compute_ssim(ref: FloatArray, test: FloatArray) -> float:
    """Compute mean structural similarity (SSIM) over RGB channels in [0, 1]."""
    a = np.asarray(ref[..., :3], dtype=np.float64)
    b = np.asarray(test[..., :3], dtype=np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    win = (min(7, a.shape[0]), min(7, a.shape[1]), 1)

    mu_a = uniform_filter(a, size=win, mode="reflect")
    mu_b = uniform_filter(b, size=win, mode="reflect")
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(0.0, uniform_filter(a * a, size=win, mode="reflect") - mu_a2)
    sig_b2 = np.maximum(0.0, uniform_filter(b * b, size=win, mode="reflect") - mu_b2)
    sig_ab = uniform_filter(a * b, size=win, mode="reflect") - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    if max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]):
        return False
    if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
        return False
    o1 = _orient(a[0], a[1], b[0], b[1], c[0], c[1])
    o2 = _orient(a[0], a[1], b[0], b[1], d[0], d[1])
    o3 = _orient(c[0], c[1], d[0], d[1], a[0], a[1])
    o4 = _orient(c[0], c[1], d[0], d[1], b[0], b[1])
    return (o1 * o2 < -1e-12) and (o3 * o4 < -1e-12)


def _flatten_segment(seg: CubicBezierSegment, subdiv: int) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(subdiv):
        t = k / subdiv
        u = 1.0 - t
        x = (
            (u ** 3) * seg.p0[0]
            + 3.0 * (u ** 2) * t * seg.p1[0]
            + 3.0 * u * (t ** 2) * seg.p2[0]
            + (t ** 3) * seg.p3[0]
        )
        y = (
            (u ** 3) * seg.p0[1]
            + 3.0 * (u ** 2) * t * seg.p1[1]
            + 3.0 * u * (t ** 2) * seg.p2[1]
            + (t ** 3) * seg.p3[1]
        )
        pts.append((x, y))
    return pts


def count_self_intersections(
    curves_by_region: dict[int, list[CubicBezierSegment]],
    subdiv: int = 8,
) -> int:
    """Count proper segment-segment self-intersections (SelfX) per region loop."""
    total_self_x = 0
    for segs in curves_by_region.values():
        poly: list[tuple[float, float]] = []
        for s in segs:
            poly.extend(_flatten_segment(s, subdiv))
        n = len(poly)
        if n < 4:
            continue
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = poly[j]
                d = poly[(j + 1) % n]
                if _segments_intersect(a, b, c, d):
                    total_self_x += 1
    return total_self_x


def count_svg_primitives(svg_text: str) -> tuple[int, int]:
    """Return (path_count, segment_count) parsed from SVG <path> elements."""
    root = ET.fromstring(svg_text)
    path_count = 0
    seg_count = 0
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "path":
            path_count += 1
            d = elem.attrib.get("d", "")
            seg_count += len(re.findall(r"[CLcl]", d))
    return path_count, seg_count
