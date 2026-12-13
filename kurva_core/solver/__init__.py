"""Solver package: Polak-Ribiere CG optimizer and MDL Bezier fitting."""

from __future__ import annotations

from kurva_core.solver.mdl_dp import (
    compute_chord_times,
    eval_cubic,
    fit_data_fixed_ends,
    merge_and_swap_loop,
    solve_mdl_dp,
)
from kurva_core.solver.subpixel_lbfgs import run_polak_ribiere_cg_phase

__all__ = [
    "compute_chord_times",
    "eval_cubic",
    "fit_data_fixed_ends",
    "merge_and_swap_loop",
    "run_polak_ribiere_cg_phase",
    "solve_mdl_dp",
]
