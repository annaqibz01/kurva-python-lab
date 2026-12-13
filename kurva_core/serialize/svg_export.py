"""Stage 7 SvgWriter: Compound hole subpaths, color grouping, hairline seam compensation, and opacity."""

from __future__ import annotations

from kurva_core.topology.bezier_fitter import CubicBezierSegment
from kurva_core.topology.dcel import BoundaryGraph
from kurva_core.topology.regions import Region


def _hex_color(rgba_u8: tuple[int, int, int, int]) -> str:
    return f"#{rgba_u8[0]:02x}{rgba_u8[1]:02x}{rgba_u8[2]:02x}"


def _format_opacity(alpha_u8: int) -> str:
    if alpha_u8 >= 251:
        return "1.00"
    return f"{alpha_u8 / 255.0:.2f}"


def _segments_to_path_d(segs: list[CubicBezierSegment], reverse: bool = False) -> str:
    if not segs:
        return ""
    ordered = list(reversed(segs)) if reverse else segs
    parts: list[str] = []
    for idx, s in enumerate(ordered):
        p0, p1, p2, p3 = (s.p3, s.p2, s.p1, s.p0) if reverse else (s.p0, s.p1, s.p2, s.p3)
        if idx == 0:
            parts.append(f"M {p0[0]:.4f} {p0[1]:.4f}")
        parts.append(
            f"C {p1[0]:.4f} {p1[1]:.4f} {p2[0]:.4f} {p2[1]:.4f} {p3[0]:.4f} {p3[1]:.4f}"
        )
    parts.append("Z")
    return " ".join(parts)


def export_graph_svg(
    graph: BoundaryGraph,
    curves_by_region: dict[int, list[CubicBezierSegment]],
    hairline_seam: bool = True,
    group_by_color: bool = False,
) -> str:
    """Serialize BoundaryGraph + Bezier curves into an SVG document."""
    w, h = graph.width, graph.height
    reg_by_id = {r.region_id: r for r in graph.regions}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">'
    ]

    def build_path_d(reg: Region) -> str:
        segs = curves_by_region.get(reg.region_id, [])
        d_parts = [_segments_to_path_d(segs, reverse=False)]
        for cid in reg.child_regions:
            c_segs = curves_by_region.get(cid, [])
            if c_segs:
                d_parts.append(_segments_to_path_d(c_segs, reverse=True))
        return " ".join(p for p in d_parts if p)

    def render_path(reg: Region, d: str) -> str:
        fill = _hex_color(reg.rgba_u8)
        op = _format_opacity(reg.rgba_u8[3])
        stroke_attr = f' stroke="{fill}" stroke-width="0.09375"' if hairline_seam else ""
        rule_attr = ' fill-rule="evenodd"' if reg.child_regions else ""
        return f'  <path fill="{fill}" opacity="{op}"{rule_attr}{stroke_attr} d="{d}"/>'

    if group_by_color:
        groups: dict[tuple[int, int, int, int], list[Region]] = {}
        for r in graph.regions:
            if r.region_id in curves_by_region:
                groups.setdefault(r.rgba_u8, []).append(r)
        for rgba, regs in groups.items():
            lines.append(f'  <g fill="{_hex_color(rgba)}" opacity="{_format_opacity(rgba[3])}">')
            for r in regs:
                d = build_path_d(r)
                if d:
                    lines.append("  " + render_path(r, d))
            lines.append("  </g>")
    else:
        for r in graph.regions:
            if r.region_id not in curves_by_region:
                continue
            d = build_path_d(r)
            if d:
                lines.append(render_path(r, d))

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def export_svg(
    graph: BoundaryGraph,
    curves_by_region: dict[int, list[CubicBezierSegment]],
    hairline_seam: bool = True,
) -> str:
    """Compatibility alias for export_graph_svg."""
    return export_graph_svg(graph, curves_by_region, hairline_seam=hairline_seam)
