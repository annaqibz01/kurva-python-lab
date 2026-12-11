"""Vectorization profile presets and confidence-blended parameter resolution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from kurva_core.inference.profile_router import ProfileRoutingResult

ProfileName = Literal["auto", "logo", "line_art", "illustration", "photo"]
ResolvedProfileName = Literal["logo", "line_art", "illustration", "photo"]


@dataclass(frozen=True)
class VectorProfileConfig:
    """Immutable parameter bundle controlling quantization, topology, and Bezier fitting."""

    name: ResolvedProfileName
    plateau_sampling: bool
    collinear_unmixing: bool
    extremum_anchoring: bool
    max_colors: int
    merge_delta_e: float
    min_area_px: int
    speckle_contrast_guard: float
    protect_elongated_strokes: bool
    corner_angle_deg: float
    bezier_tolerance_px: float
    allow_primitive_snap: bool
    psf_sigma: float = 0.55
    elastica_lambda1: float = 0.08
    elastica_lambda2: float = 0.04
    corner_penalty_beta: float = 0.025
    photo_contrast_threshold: float = 0.12


PROFILE_PRESETS: dict[ResolvedProfileName, VectorProfileConfig] = {
    "logo": VectorProfileConfig(
        name="logo",
        plateau_sampling=True,
        collinear_unmixing=True,
        extremum_anchoring=False,
        max_colors=8,
        merge_delta_e=0.035,
        min_area_px=8,
        speckle_contrast_guard=0.0,
        protect_elongated_strokes=False,
        corner_angle_deg=115.0,
        bezier_tolerance_px=0.55,
        allow_primitive_snap=True,
        psf_sigma=0.55,
        elastica_lambda1=0.08,
        elastica_lambda2=0.04,
        corner_penalty_beta=0.025,
        photo_contrast_threshold=0.12,
    ),
    "line_art": VectorProfileConfig(
        name="line_art",
        plateau_sampling=True,
        collinear_unmixing=True,
        extremum_anchoring=True,
        max_colors=3,
        merge_delta_e=0.045,
        min_area_px=3,
        speckle_contrast_guard=0.10,
        protect_elongated_strokes=True,
        corner_angle_deg=110.0,
        bezier_tolerance_px=0.50,
        allow_primitive_snap=True,
        psf_sigma=0.50,
        elastica_lambda1=0.06,
        elastica_lambda2=0.03,
        corner_penalty_beta=0.020,
        photo_contrast_threshold=0.12,
    ),
    "illustration": VectorProfileConfig(
        name="illustration",
        plateau_sampling=False,
        collinear_unmixing=True,
        extremum_anchoring=True,
        max_colors=24,
        merge_delta_e=0.025,
        min_area_px=5,
        speckle_contrast_guard=0.14,
        protect_elongated_strokes=False,
        corner_angle_deg=120.0,
        bezier_tolerance_px=0.65,
        allow_primitive_snap=False,
        psf_sigma=0.55,
        elastica_lambda1=0.10,
        elastica_lambda2=0.05,
        corner_penalty_beta=0.035,
        photo_contrast_threshold=0.12,
    ),
    "photo": VectorProfileConfig(
        name="photo",
        plateau_sampling=False,
        collinear_unmixing=False,
        extremum_anchoring=True,
        max_colors=32,
        merge_delta_e=0.016,
        min_area_px=6,
        speckle_contrast_guard=0.12,
        protect_elongated_strokes=False,
        corner_angle_deg=135.0,
        bezier_tolerance_px=0.75,
        allow_primitive_snap=False,
        psf_sigma=0.55,
        elastica_lambda1=0.12,
        elastica_lambda2=0.06,
        corner_penalty_beta=0.045,
        photo_contrast_threshold=0.12,
    ),
}


def get_profile_preset(name: ResolvedProfileName) -> VectorProfileConfig:
    """Return the immutable preset for a resolved profile name."""
    return PROFILE_PRESETS[name]


def _blend_float(
    probs: dict[str, float],
    attr: str,
    fallback: float,
) -> float:
    total_w = 0.0
    acc = 0.0
    for key, preset in PROFILE_PRESETS.items():
        w = float(probs.get(key, 0.0))
        if w > 0.0:
            acc += w * float(getattr(preset, attr))
            total_w += w
    return (acc / total_w) if total_w > 1e-6 else fallback


def resolve_profile_config(
    routing: ProfileRoutingResult,
    overrides: dict[str, Any] | None = None,
) -> VectorProfileConfig:
    """Resolve a VectorProfileConfig from routing results and explicit overrides."""
    base = PROFILE_PRESETS[routing.selected_profile]
    cfg = base

    if routing.source != "manual" and routing.confidence < 0.85 and routing.probabilities:
        probs = routing.probabilities
        blended_colors = int(round(_blend_float(probs, "max_colors", float(base.max_colors))))
        blended_min_area = int(round(_blend_float(probs, "min_area_px", float(base.min_area_px))))
        cfg = replace(
            cfg,
            max_colors=max(2, blended_colors),
            merge_delta_e=_blend_float(probs, "merge_delta_e", base.merge_delta_e),
            min_area_px=max(2, blended_min_area),
            speckle_contrast_guard=_blend_float(
                probs, "speckle_contrast_guard", base.speckle_contrast_guard
            ),
            corner_angle_deg=_blend_float(probs, "corner_angle_deg", base.corner_angle_deg),
            bezier_tolerance_px=_blend_float(
                probs, "bezier_tolerance_px", base.bezier_tolerance_px
            ),
        )

    if routing.suggested_params:
        updates: dict[str, Any] = {}
        for key in (
            "merge_delta_e",
            "speckle_contrast_guard",
            "corner_angle_deg",
            "bezier_tolerance_px",
        ):
            if key in routing.suggested_params:
                updates[key] = float(routing.suggested_params[key])
        if updates:
            cfg = replace(cfg, **updates)

    if overrides:
        clean: dict[str, Any] = {}
        for key, val in overrides.items():
            if val is None or not hasattr(cfg, key):
                continue
            if key in ("max_colors", "min_area_px") and int(val) <= 0:
                continue
            clean[key] = val
        if clean:
            cfg = replace(cfg, **clean)

    return cfg
