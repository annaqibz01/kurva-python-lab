"""Configurable micro-stroke planar SVG exporter."""

from __future__ import annotations

from dataclasses import dataclass

from kurva_core.topology.planar_graph import HalfEdgeRef, PlanarGraph, SharedEdge


@dataclass(frozen=True)
class SvgExportConfig:
    """Configuration for planar SVG export."""

    micro_stroke_width: float = 0.35
    precision: int = 3


@dataclass(frozen=True)
class BezierSegment:
    """Cubic Bezier (or straight line) segment on a SharedEdge."""

    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    p3: tuple[float, float]
    is_line: bool = False


def _fmt(val: float, precision: int) -> str:
    s = f"{val:.{precision}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _ring_to_path_commands(
    ring: tuple[HalfEdgeRef, ...],
    edges: list[SharedEdge],
    precision: int,
) -> str:
    if not ring:
        return ""
    parts: list[str] = []
    started = False
    for ref in ring:
        edge = edges[ref.edge_id]
        prims = edge.primitives
        if prims:
            seq = prims if ref.forward else list(reversed(prims))
            for seg in seq:
                assert isinstance(seg, BezierSegment)
                p0, p1, p2, p3 = (
                    (seg.p0, seg.p1, seg.p2, seg.p3)
                    if ref.forward
                    else (seg.p3, seg.p2, seg.p1, seg.p0)
                )
                if not started:
                    parts.append(f"M {_fmt(p0[0], precision)} {_fmt(p0[1], precision)}")
                    started = True
                if seg.is_line:
                    parts.append(f"L {_fmt(p3[0], precision)} {_fmt(p3[1], precision)}")
                else:
                    parts.append(
                        "C "
                        f"{_fmt(p1[0], precision)} {_fmt(p1[1], precision)} "
                        f"{_fmt(p2[0], precision)} {_fmt(p2[1], precision)} "
                        f"{_fmt(p3[0], precision)} {_fmt(p3[1], precision)}"
                    )
        else:
            pts = edge.points if ref.forward else edge.points[::-1]
            if not started:
                parts.append(
                    f"M {_fmt(float(pts[0, 0]), precision)} {_fmt(float(pts[0, 1]), precision)}"
                )
                started = True
            for idx in range(1, len(pts)):
                parts.append(
                    f"L {_fmt(float(pts[idx, 0]), precision)} "
                    f"{_fmt(float(pts[idx, 1]), precision)}"
                )
    parts.append("Z")
    return " ".join(parts)


def count_planar_segments(graph: PlanarGraph) -> int:
    """Count total fitted segments (or polyline segments) across shared edges."""
    total = 0
    for edge in graph.edges:
        if edge.primitives:
            total += len(edge.primitives)
        else:
            total += max(0, len(edge.points) - 1)
    return total


def export_planar_svg(
    graph: PlanarGraph,
    config: SvgExportConfig | None = None,
) -> str:
    """Export a PlanarGraph as SVG with fill-rule='evenodd' and optional micro-stroke."""
    cfg = config or SvgExportConfig()
    p = max(1, int(cfg.precision))
    w, h = graph.width, graph.height

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
    ]
    for face in sorted(graph.faces, key=lambda f: (-f.area_px, f.face_id)):
        d_parts = [_ring_to_path_commands(face.outer_ring, graph.edges, p)]
        for hole in face.hole_rings:
            d_parts.append(_ring_to_path_commands(hole, graph.edges, p))
        d_str = " ".join(part for part in d_parts if part)
        if not d_str:
            continue
        r, g, b = face.color_srgb
        fill_hex = f"#{r:02x}{g:02x}{b:02x}"
        if cfg.micro_stroke_width > 0.0:
            sw = _fmt(float(cfg.micro_stroke_width), p)
            stroke_attr = f'stroke="{fill_hex}" stroke-width="{sw}" stroke-linejoin="round"'
        else:
            stroke_attr = 'stroke="none"'
        lines.append(
            f'  <path d="{d_str}" fill="{fill_hex}" fill-rule="evenodd" {stroke_attr} />'
        )
    lines.append("</svg>")
    return "\n".join(lines)
