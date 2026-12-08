"""Stage 3 sub-pixel L-BFGS, Levien quartic, primitives, and MDL DP solver."""

from __future__ import annotations

from kurva_core.solver.levien_quartic import (
    CurveMomentsPrefix,
    arc_to_cubic_goldapp,
    cubic_signed_area,
    fit_g1_cubic_quartic,
)
from kurva_core.solver.mdl_dp import FittedChain, solve_mdl_dp
from kurva_core.solver.primitives import (
    CirclePrimitive,
    CircularArc,
    CubicBezier,
    EllipsePrimitive,
    EllipticalArc,
    LineSegment,
    Primitive,
    RoundedRectPrimitive,
    fit_circle_taubin_fast,
    fit_circle_taubin_odf,
    fit_ellipse_odf,
    fit_rounded_rect,
    primitive_perp_residuals,
)
from kurva_core.solver.subpixel_lbfgs import RefinedChain, refine_chain_lbfgs

__all__ = [
    "CirclePrimitive",
    "CircularArc",
    "CubicBezier",
    "CurveMomentsPrefix",
    "EllipsePrimitive",
    "EllipticalArc",
    "FittedChain",
    "LineSegment",
    "Primitive",
    "RefinedChain",
    "RoundedRectPrimitive",
    "arc_to_cubic_goldapp",
    "cubic_signed_area",
    "fit_circle_taubin_fast",
    "fit_circle_taubin_odf",
    "fit_ellipse_odf",
    "fit_g1_cubic_quartic",
    "fit_rounded_rect",
    "primitive_perp_residuals",
    "refine_chain_lbfgs",
    "solve_mdl_dp",
]
