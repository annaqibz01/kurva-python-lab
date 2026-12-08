"""SVG rasterization, CIEDE2000 color error, and primitive complexity metrics."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET

import colour
import numpy as np
import resvg_py
from PIL import Image

_PRIMITIVE_TAGS = frozenset({"path", "circle", "ellipse", "rect", "polygon", "polyline"})
_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")
_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def rasterize_svg_resvg(svg_text: str, width: int, height: int) -> np.ndarray:
    """Rasterize an SVG document via resvg_py into an (H, W, 3) uint8 sRGB array."""
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        width=width,
        height=height,
        background="#ffffff",
    )
    with Image.open(io.BytesIO(png_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _srgb_to_lab_d65(image_srgb: np.ndarray) -> np.ndarray:
    """Convert uint8 or [0, 1] sRGB image to CIE Lab D65 in float64."""
    arr = np.asarray(image_srgb)
    srgb = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float64)
    srgb = np.clip(srgb, 0.0, 1.0)
    xyz = colour.sRGB_to_XYZ(srgb)
    return colour.XYZ_to_Lab(xyz)


def compute_ciede2000_mean(ref_srgb: np.ndarray, test_srgb: np.ndarray) -> float:
    """Compute mean CIEDE2000 color difference in float64."""
    ref_lab = _srgb_to_lab_d65(ref_srgb)
    test_lab = _srgb_to_lab_d65(test_srgb)
    delta_e = colour.delta_E(ref_lab, test_lab, method="CIE 2000")
    return float(np.mean(delta_e))


def _local_tag(tag: str) -> str:
    """Strip XML namespace prefix from an ElementTree tag."""
    return tag.rsplit("}", 1)[-1].lower()


def count_svg_primitives_and_params(svg_text: str) -> dict[str, int]:
    """Count vector primitives, path commands, and numeric parameters in an SVG."""
    root = ET.fromstring(svg_text)
    counts: dict[str, int] = {
        "total_primitives": 0,
        "path_count": 0,
        "shape_count": 0,
        "path_commands": 0,
        "numeric_params": 0,
    }
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag not in _PRIMITIVE_TAGS:
            continue
        counts["total_primitives"] += 1
        if tag == "path":
            counts["path_count"] += 1
            d_attr = elem.attrib.get("d", "")
            counts["path_commands"] += len(_CMD_RE.findall(d_attr))
            counts["numeric_params"] += len(_NUM_RE.findall(d_attr))
        else:
            counts["shape_count"] += 1
            for attr in ("cx", "cy", "r", "rx", "ry", "x", "y", "width", "height", "points"):
                if attr in elem.attrib:
                    counts["numeric_params"] += len(_NUM_RE.findall(elem.attrib[attr]))
    return counts


def evaluate_svg_pair(ref_srgb: np.ndarray, svg_text: str) -> dict[str, float | int]:
    """Rasterize SVG to reference dimensions and compute CIEDE2000 + complexity stats."""
    height, width = ref_srgb.shape[:2]
    rendered = rasterize_svg_resvg(svg_text, width=width, height=height)
    de2000 = compute_ciede2000_mean(ref_srgb, rendered)
    stats = count_svg_primitives_and_params(svg_text)
    return {
        "ciede2000_mean": de2000,
        **stats,
    }
