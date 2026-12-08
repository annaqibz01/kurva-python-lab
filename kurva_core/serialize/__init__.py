"""Stage 4 containment DAG and dual planar-graph SVG serialization."""

from __future__ import annotations

from kurva_core.serialize.containment import ContainmentDAG, build_containment_dag
from kurva_core.serialize.svg_export import SvgMode, export_svg

__all__ = ["ContainmentDAG", "SvgMode", "build_containment_dag", "export_svg"]
