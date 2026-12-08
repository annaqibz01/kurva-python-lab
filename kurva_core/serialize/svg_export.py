"""Stage 4: Dual Planar-Graph SVG serialization with gradients & albedo merge."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from kurva_core.color.spaces import linear_to_srgb, oklab_to_linear_rgb
from kurva_core.serialize.albedo_merge import MergedRenderItem, merge_cross_face_albedos
from kurva_core.serialize.containment import ContainmentDAG, build_containment_dag
from kurva_core.serialize.gradients import (
    FaceFill,
    GradientDef,
    LinearGradientDef,
)
from kurva_core.solver.levien_quartic import arc_to_cubic_goldapp
from kurva_core.solver.primitives import (
    CirclePrimitive,
    CircularArc,
    CubicBezier,
    EllipsePrimitive,
    EllipticalArc,
    LineSegment,
    Primitive,
    RoundedRectPrimitive,
)
from kurva_core.topology.dcel import DCEL

SvgMode = Literal["watertight_stacked", "exact_cutout"]


def _oklab_to_svg_rgb(oklab: tuple[float, float, float]) -> str:
    """Convert an Oklab tuple to an sRGB `rgb(r,g,b)` CSS color string."""
    arr = np.array([[list(oklab)]], dtype=np.float64)
    lin = oklab_to_linear_rgb(arr, dtype=np.float64)
    srgb = linear_to_srgb(lin, dtype=np.float64)[0, 0]
    r, g, b = (int(np.clip(round(float(c) * 255.0), 0, 255)) for c in srgb)
    return f"rgb({r},{g},{b})"


def _primitives_to_path_d(prims: list[Primitive], closed: bool = True) -> str:
    """Serialize a list of fitted primitives into an SVG path `d` attribute."""
    if not prims:
        return ""
    parts: list[str] = []
    first = prims[0]
    if isinstance(first, (LineSegment, CircularArc, EllipticalArc, CubicBezier)):
        parts.append(f"M {first.p0[0]:.3f} {first.p0[1]:.3f}")
    for prim in prims:
        if isinstance(prim, LineSegment):
            parts.append(f"L {prim.p1[0]:.3f} {prim.p1[1]:.3f}")
        elif isinstance(prim, CubicBezier):
            parts.append(
                f"C {prim.p1[0]:.3f} {prim.p1[1]:.3f} "
                f"{prim.p2[0]:.3f} {prim.p2[1]:.3f} {prim.p3[0]:.3f} {prim.p3[1]:.3f}"
            )
        elif isinstance(prim, CircularArc):
            dtheta = prim.theta1 - prim.theta0
            while dtheta > math.pi:
                dtheta -= 2.0 * math.pi
            while dtheta < -math.pi:
                dtheta += 2.0 * math.pi
            steps = max(1, int(math.ceil(abs(dtheta) / (0.5 * math.pi))))
            for s in range(steps):
                t0 = prim.theta0 + (s / steps) * dtheta
                t1 = prim.theta0 + ((s + 1) / steps) * dtheta
                _, b1, b2, b3 = arc_to_cubic_goldapp(prim.center, prim.radius, t0, t1)
                parts.append(
                    f"C {b1[0]:.3f} {b1[1]:.3f} {b2[0]:.3f} {b2[1]:.3f} {b3[0]:.3f} {b3[1]:.3f}"
                )
        elif isinstance(prim, EllipticalArc):
            parts.append(
                f"A {prim.rx:.3f} {prim.ry:.3f} {math.degrees(prim.angle):.3f} "
                f"0 1 {prim.p1[0]:.3f} {prim.p1[1]:.3f}"
            )
    if closed:
        parts.append("Z")
    return " ".join(parts)


def _whole_shape_element(prim: Primitive, fill: str, extra_attrs: str = "") -> str:
    """Emit clean <circle>, <ellipse>, or <rect> for whole-shape primitives."""
    if isinstance(prim, CirclePrimitive):
        return (
            f'<circle cx="{prim.center[0]:.3f}" cy="{prim.center[1]:.3f}" '
            f'r="{prim.radius:.3f}" fill="{fill}"{extra_attrs}/>'
        )
    if isinstance(prim, EllipsePrimitive):
        deg = math.degrees(prim.angle)
        tf = f' transform="rotate({deg:.3f} {prim.center[0]:.3f} {prim.center[1]:.3f})"'
        return (
            f'<ellipse cx="{prim.center[0]:.3f}" cy="{prim.center[1]:.3f}" '
            f'rx="{prim.rx:.3f}" ry="{prim.ry:.3f}" fill="{fill}"{tf}{extra_attrs}/>'
        )
    if isinstance(prim, RoundedRectPrimitive):
        rx_attr = f' rx="{prim.rx:.3f}" ry="{prim.ry:.3f}"' if prim.rx > 0.0 else ""
        return (
            f'<rect x="{prim.x:.3f}" y="{prim.y:.3f}" '
            f'width="{prim.width:.3f}" height="{prim.height:.3f}"'
            f'{rx_attr} fill="{fill}"{extra_attrs}/>'
        )
    raise TypeError(f"Not a whole-shape primitive: {type(prim).__name__}")


def _format_gradient_def(grad: GradientDef) -> list[str]:
    """Serialize a LinearGradientDef or RadialGradientDef into SVG <defs> lines."""
    if isinstance(grad, LinearGradientDef):
        hdr = (
            f'    <linearGradient id="{grad.grad_id}" gradientUnits="userSpaceOnUse" '
            f'color-interpolation="linearRGB" '
            f'x1="{grad.x1:.3f}" y1="{grad.y1:.3f}" x2="{grad.x2:.3f}" y2="{grad.y2:.3f}">'
        )
        end_tag = "    </linearGradient>"
    else:
        hdr = (
            f'    <radialGradient id="{grad.grad_id}" gradientUnits="userSpaceOnUse" '
            f'color-interpolation="linearRGB" '
            f'cx="{grad.cx:.3f}" cy="{grad.cy:.3f}" r="{grad.r:.3f}" '
            f'fx="{grad.fx:.3f}" fy="{grad.fy:.3f}">'
        )
        end_tag = "    </radialGradient>"

    out = [hdr]
    for s in grad.stops:
        col = _oklab_to_svg_rgb(s.color_oklab)
        op_attr = f' stop-opacity="{s.opacity:.3f}"' if s.opacity < 0.999 else ""
        out.append(f'      <stop offset="{s.offset:.4f}" stop-color="{col}"{op_attr}/>')
    out.append(end_tag)
    return out


def _emit_prims(prims: list[Primitive], fill: str, extra_attrs: str) -> str | None:
    if len(prims) == 1 and isinstance(
        prims[0], (CirclePrimitive, EllipsePrimitive, RoundedRectPrimitive)
    ):
        return "  " + _whole_shape_element(prims[0], fill, extra_attrs)
    d_str = _primitives_to_path_d(prims, closed=True)
    return f'  <path d="{d_str}" fill="{fill}"{extra_attrs}/>' if d_str else None


def export_svg(
    dcel: DCEL,
    face_primitives: dict[int, list[Primitive]],
    wire_primitives: list[tuple[list[Primitive], tuple[float, float, float]]],
    width: int,
    height: int,
    mode: SvgMode = "watertight_stacked",
    dag: ContainmentDAG | None = None,
    face_fills: dict[int, FaceFill] | None = None,
    enable_albedo_merge: bool = True,
) -> str:
    """Serialize DCEL faces, gradients, and merged albedos into dual-mode SVG."""
    if dag is None:
        dag = build_containment_dag(dcel)

    resolved_fills: dict[int, FaceFill] = {}
    resolved_prims: dict[int, list[Primitive]] = {}
    for fid in dag.ordered_faces:
        face = dcel.faces[fid]
        resolved_fills[fid] = (face_fills or {}).get(fid, FaceFill(base_color=face.oklab_color))
        prims = face_primitives.get(fid, [])
        if not prims:
            poly = dcel.face_polygon(fid)
            if len(poly) >= 3:
                prims = [
                    LineSegment(p0=poly[i], p1=poly[(i + 1) % len(poly)])
                    for i in range(len(poly))
                ]
        resolved_prims[fid] = prims

    if mode == "watertight_stacked" and enable_albedo_merge:
        items = merge_cross_face_albedos(dcel, dag, resolved_prims, resolved_fills)
    else:
        items = [
            MergedRenderItem(
                face_ids=[fid],
                base_color=resolved_fills[fid].base_color,
                base_gradient=resolved_fills[fid].base_gradient,
                base_primitives=resolved_prims[fid],
                overlays=[(resolved_prims[fid], ov) for ov in resolved_fills[fid].overlays],
                is_underlying=False,
                is_pinwheel=fid in dag.pinwheel_faces,
            )
            for fid in dag.ordered_faces
        ]

    defs_map: dict[str, GradientDef] = {}
    for item in items:
        if item.base_gradient is not None:
            defs_map[item.base_gradient.grad_id] = item.base_gradient
        for _ov_p, ov_g in item.overlays:
            defs_map[ov_g.grad_id] = ov_g

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    ]
    if defs_map:
        lines.append("  <defs>")
        for grad in defs_map.values():
            lines.extend(_format_gradient_def(grad))
        lines.append("  </defs>")

    for item in items:
        if not item.base_primitives:
            continue
        fill = (
            f"url(#{item.base_gradient.grad_id})"
            if item.base_gradient
            else _oklab_to_svg_rgb(item.base_color)
        )
        extra_attrs = ""
        if mode == "watertight_stacked" and item.is_underlying:
            setback_w = 0.65 if item.is_pinwheel else 0.50
            extra_attrs = f' stroke="{fill}" stroke-width="{setback_w:.2f}" stroke-linejoin="round"'
        elif mode == "exact_cutout":
            extra_attrs = ' stroke="none"'

        el = _emit_prims(item.base_primitives, fill, extra_attrs)
        if el:
            lines.append(el)
        for ov_prims, ov_grad in item.overlays:
            ov_el = _emit_prims(ov_prims, f"url(#{ov_grad.grad_id})", ' stroke="none"')
            if ov_el:
                lines.append(ov_el)

    for w_prims, w_oklab in wire_primitives:
        stroke_col = _oklab_to_svg_rgb(w_oklab)
        d_str = _primitives_to_path_d(w_prims, closed=False)
        if d_str:
            lines.append(
                f'  <path d="{d_str}" fill="none" stroke="{stroke_col}" '
                f'stroke-width="1.0" stroke-linecap="round" stroke-linejoin="round"/>'
            )

    lines.append("</svg>")
    return "\n".join(lines)


__all__ = ["SvgMode", "export_svg"]
