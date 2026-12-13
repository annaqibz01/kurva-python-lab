"""Stage 7 Exporter containment hierarchy for compound hole subpaths."""

from __future__ import annotations

from kurva_core.topology.dcel import BoundaryGraph
from kurva_core.topology.regions import Region


def _point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            x_int = (x1 - x0) * (y - y0) / (y1 - y0 + 1e-18) + x0
            if x < x_int:
                inside = not inside
    return inside


def build_containment_dag(graph: BoundaryGraph) -> dict[int, list[int]]:
    """Populate parent_region_id and child_regions for compound hole subpaths."""
    polys: dict[int, list[tuple[float, float]]] = {}
    for reg in graph.regions:
        reg.parent_region_id = -1
        reg.child_regions = []
        if len(reg.contour_elements) >= 3:
            polys[reg.region_id] = [(graph.nodes[ce.node_idx].x, graph.nodes[ce.node_idx].y) for ce in reg.contour_elements]

    ordered = sorted(graph.regions, key=lambda r: r.area, reverse=True)
    for idx, child in enumerate(ordered):
        c_poly = polys.get(child.region_id)
        if not c_poly:
            continue
        # Test centroid/first vertex inside larger candidate parents (smallest enclosing wins)
        probe = c_poly[0]
        best_parent: Region | None = None
        for cand in ordered[:idx]:
            if cand.area <= child.area + 1e-9:
                continue
            p_poly = polys.get(cand.region_id)
            if p_poly and _point_in_polygon(probe, p_poly):
                best_parent = cand
        if best_parent is not None:
            child.parent_region_id = best_parent.region_id
            best_parent.child_regions.append(child.region_id)

    return {r.region_id: list(r.child_regions) for r in graph.regions}
