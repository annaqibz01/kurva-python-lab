"""Supersampled scanline rasterizer for SVG <path> commands (M, L, C, Z)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_TOKEN_RE = re.compile(r"[MLCZmlcz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_hex_rgb(color: str) -> tuple[float, float, float]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return (0.0, 0.0, 0.0)
    return (int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0)


def _flatten_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (u ** 3) * p0[0] + 3.0 * (u ** 2) * t * p1[0] + 3.0 * u * (t ** 2) * p2[0] + (t ** 3) * p3[0]
        y = (u ** 3) * p0[1] + 3.0 * (u ** 2) * t * p1[1] + 3.0 * u * (t ** 2) * p2[1] + (t ** 3) * p3[1]
        pts.append((x, y))
    return pts


def _parse_path_subpaths(d: str) -> list[list[tuple[float, float]]]:
    tokens = _TOKEN_RE.findall(d)
    subpaths: list[list[tuple[float, float]]] = []
    cur_poly: list[tuple[float, float]] = []
    cur_pt = (0.0, 0.0)
    start_pt = (0.0, 0.0)
    cmd = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in "MLCZmlcz":
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                if cur_poly:
                    subpaths.append(cur_poly)
                    cur_poly = []
                cur_pt = start_pt
            continue
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            if cmd == "m":
                x += cur_pt[0]
                y += cur_pt[1]
            if cur_poly:
                subpaths.append(cur_poly)
            cur_pt = (x, y)
            start_pt = cur_pt
            cur_poly = [cur_pt]
            cmd = "L" if cmd == "M" else "l"
            i += 2
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            if cmd == "l":
                x += cur_pt[0]
                y += cur_pt[1]
            cur_pt = (x, y)
            cur_poly.append(cur_pt)
            i += 2
        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            if cmd == "c":
                x1 += cur_pt[0]
                y1 += cur_pt[1]
                x2 += cur_pt[0]
                y2 += cur_pt[1]
                x3 += cur_pt[0]
                y3 += cur_pt[1]
            cur_poly.extend(_flatten_cubic(cur_pt, (x1, y1), (x2, y2), (x3, y3)))
            cur_pt = (x3, y3)
            i += 6
        else:
            i += 1
    if cur_poly:
        subpaths.append(cur_poly)
    return subpaths


def _rasterize_subpaths_mask(
    subpaths: list[list[tuple[float, float]]],
    sw: int,
    sh: int,
    ss: int,
    fill_rule: str,
) -> NDArray[np.bool_]:
    mask = np.zeros((sh, sw), dtype=bool)
    edges: list[tuple[float, float, float, float]] = []
    min_y_px, max_y_px = sh, 0
    for poly in subpaths:
        n = len(poly)
        if n < 3:
            continue
        for k in range(n):
            x0, y0 = poly[k][0] * ss, poly[k][1] * ss
            x1, y1 = poly[(k + 1) % n][0] * ss, poly[(k + 1) % n][1] * ss
            if abs(y1 - y0) < 1e-12:
                continue
            edges.append((x0, y0, x1, y1))
            min_y_px = min(min_y_px, int(np.floor(min(y0, y1))))
            max_y_px = max(max_y_px, int(np.ceil(max(y0, y1))))

    if not edges:
        return mask

    y_start = max(0, min_y_px)
    y_end = min(sh, max_y_px + 1)
    use_evenodd = fill_rule.lower() == "evenodd"

    for sy in range(y_start, y_end):
        yf = sy + 0.5
        if use_evenodd:
            xs_cross: list[float] = []
            for x0, y0, x1, y1 in edges:
                if (y0 > yf) != (y1 > yf):
                    xs_cross.append(x0 + (yf - y0) * (x1 - x0) / (y1 - y0))
            xs_cross.sort()
            for j in range(0, len(xs_cross) - 1, 2):
                c0 = max(0, int(np.ceil(xs_cross[j] - 0.5)))
                c1 = min(sw, int(np.ceil(xs_cross[j + 1] - 0.5)))
                if c1 > c0:
                    mask[sy, c0:c1] = True
        else:
            cross_w: list[tuple[float, int]] = []
            for x0, y0, x1, y1 in edges:
                if y0 <= yf < y1:
                    cross_w.append((x0 + (yf - y0) * (x1 - x0) / (y1 - y0), 1))
                elif y1 <= yf < y0:
                    cross_w.append((x0 + (yf - y0) * (x1 - x0) / (y1 - y0), -1))
            cross_w.sort(key=lambda item: item[0])
            winding = 0
            for j in range(len(cross_w) - 1):
                winding += cross_w[j][1]
                if winding != 0:
                    c0 = max(0, int(np.ceil(cross_w[j][0] - 0.5)))
                    c1 = min(sw, int(np.ceil(cross_w[j + 1][0] - 0.5)))
                    if c1 > c0:
                        mask[sy, c0:c1] = True
    return mask


def rasterize_svg_scanline(
    svg_text: str,
    width: int,
    height: int,
    supersample: int = 3,
    bg_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> FloatArray:
    """Rasterize SVG <path> elements to float64 RGBA [0, 1] of shape (height, width, 4)."""
    ss = max(1, supersample)
    sw, sh = width * ss, height * ss
    canvas = np.empty((sh, sw, 4), dtype=np.float64)
    canvas[:, :] = bg_rgba

    root = ET.fromstring(svg_text)

    def walk(elem: ET.Element, inh_fill: str, inh_opacity: float) -> None:
        tag = elem.tag.split("}")[-1]
        fill_str = elem.attrib.get("fill", inh_fill)
        op_val = float(elem.attrib.get("opacity", str(inh_opacity)))
        if tag == "path" and fill_str.lower() != "none":
            d = elem.attrib.get("d", "")
            fill_rule = elem.attrib.get("fill-rule", "nonzero")
            subpaths = _parse_path_subpaths(d)
            if subpaths:
                mask = _rasterize_subpaths_mask(subpaths, sw, sh, ss, fill_rule)
                r, g, b = _parse_hex_rgb(fill_str)
                src = np.array([r, g, b, op_val], dtype=np.float64)
                if op_val >= 0.999:
                    canvas[mask] = src
                else:
                    canvas[mask] = op_val * src + (1.0 - op_val) * canvas[mask]
        for child in elem:
            walk(child, fill_str, op_val)

    walk(root, "#000000", 1.0)
    if ss == 1:
        return np.clip(canvas, 0.0, 1.0)
    reshaped = canvas.reshape(height, ss, width, ss, 4)
    return np.clip(reshaped.mean(axis=(1, 3)), 0.0, 1.0)
