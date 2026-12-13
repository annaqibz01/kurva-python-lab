"""94-parameter registry, 10 embedded presets (P0-P9), and custom slider equations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

PRIOR_MAX = (40.0, 40.0, 40.0)
PRIOR_MIN = (0.5, 0.5, 0.5)
PRIOR_MAX_AA = (10.0, 1.0, 1.0)
PRIOR_MIN_AA = (0.25, 0.05, 0.005)
LEN_MAX = (20.0, 20.0, 20.0)
LEN_MIN = (0.05, 0.01, 0.45)
LEN_MAX_AA = (10.0, 10.0, 10.0)
LEN_MIN_AA = (0.05, 0.01, 0.45)

PRESET_NAMES = (
    "EP_CLASSIFY",
    "EP_LOGO_LOW",
    "EP_LOGO_MED",
    "EP_LOGO_HIG",
    "EP_LOGO_LOW_AA",
    "EP_LOGO_MED_AA",
    "EP_LOGO_HIG_AA",
    "EP_PHOTO_LOW",
    "EP_PHOTO_MED",
    "EP_PHOTO_HIG",
)


@dataclass(frozen=True)
class OptimizerPhaseSettings:
    """16 optimizer keys per phase (3 phases = 48 keys)."""

    cg_line_search_type: int = 0
    cg_iter_for_restart: int = 5
    cg_max_iter: int = 200
    cg_min_iter: int = 10
    cg_knock_out_count_down: int = 10
    cg_use_eps_from_step: int = 1
    cg_quad_line_srch_max_iter: int = 1
    cg_min_eps: float = 1e-6
    cg_max_eps: float = 0.01
    cg_step_fraction: float = 0.1
    cg_quad_line_srch_rel_tol: float = 0.001
    cg_max_step_size: float = 0.3
    cg_num_blind_steps: int = 50
    cg_num_seeing_steps: int = 2
    cg_blind_blend_latest: float = 0.5
    cg_rel_tol: float = 1e-5
    cg_abs_tol: float = 1e-5


@dataclass(frozen=True)
class EngineParameters:
    """Complete 94-parameter CoreEngine configuration (46 base + 3x16 phase keys)."""

    name: str = "EP_LOGO_MED_AA"
    is_anti_aliased: int = 1
    image_type_code: int = 4
    filter_type: int = 1
    reduce_noise_order: int = 1
    edge_weight_scale: float = 42.0
    edge_weight_floor: float = 0.0032
    affinity_cost_scale: float = 0.0001
    cost_per_color: float = 0.15
    use_16_hist_bins: int = 1
    use_26_connected_peaks: int = 1
    use_over_seg_diag_extr: int = 0
    max_iterations: int = 50
    lambda_pre: float = 1e-4
    lambda_initial: float = 1e-4
    lambda_final: float = 0.5
    min_num_pixels: int = 0
    num_iter_btwn_renum: int = 5
    rise_fraction: float = 0.4
    size_penalty_weight: float = 0.0
    size_penalty_power: float = 1.0
    beach_lambda_f: float = 1e-5
    color_cluster_margin: float = 0.1
    use_connected_24_iteration: int = 0
    subpixel_lambda_f: float = 0.1
    self_weight_eps: float = 0.1
    self_weight_penalty_low: float = 0.01
    self_weight_penalty_high: float = 1.0
    superpixel_lambda_f: float = 0.01
    measurement_types: tuple[int, int, int] = (1, 1, 1)
    prior_types: tuple[int, int, int] = (3, 3, 3)
    prior_strengths: tuple[float, float, float] = (1.0, 1.0, 1.0)
    length_penalty_weights: tuple[float, float, float] = (5.0, 0.5, 0.5)
    do_puncture_corners: tuple[int, int, int] = (0, 1, 0)
    is_enabled: tuple[int, int, int] = (1, 1, 1)
    optimizer_type: tuple[int, int, int] = (0, 0, 0)
    air_pressure_weight: float = 5.0
    perturbation_range: float = 0.01
    length_barrier_weight: float = 0.1
    puncture_flatness_thresh: float = 0.4
    puncture_corner_thresh: float = 1.0
    anti_inv_pot_meas_scale: float = 1.5
    anti_inv_pot_prior_scale: float = 1.5
    stat_thresh_initial: float = 1e-8
    stat_thresh_final: float = 0.2
    bezier_max_iterations: int = 20
    phases: tuple[OptimizerPhaseSettings, OptimizerPhaseSettings, OptimizerPhaseSettings] = field(
        default_factory=lambda: (
            OptimizerPhaseSettings(cg_line_search_type=5, cg_iter_for_restart=5, cg_max_iter=30, cg_min_iter=10),
            OptimizerPhaseSettings(cg_line_search_type=5, cg_iter_for_restart=25, cg_max_iter=225, cg_min_iter=50),
            OptimizerPhaseSettings(
                cg_line_search_type=5,
                cg_iter_for_restart=25,
                cg_max_iter=300,
                cg_min_iter=20,
                cg_rel_tol=2e-5,
                cg_abs_tol=0.01,
            ),
        )
    )


def _ph(
    ls: int,
    rst: tuple[int, int, int],
    mx: tuple[int, int, int],
    mn_eps: float = 1e-6,
    ko0: int = 10,
    p2_rel: float = 1e-5,
    p2_abs: float = 1e-5,
) -> tuple[OptimizerPhaseSettings, OptimizerPhaseSettings, OptimizerPhaseSettings]:
    return (
        OptimizerPhaseSettings(ls, rst[0], mx[0], 10, ko0, cg_min_eps=mn_eps),
        OptimizerPhaseSettings(ls, rst[1], mx[1], 50, 10, cg_min_eps=mn_eps),
        OptimizerPhaseSettings(ls, rst[2], mx[2], 20, 10, cg_min_eps=mn_eps, cg_rel_tol=p2_rel, cg_abs_tol=p2_abs),
    )


def _preset(
    name: str, aa: int, code: int, noise: int, mx_it: int, lp: float, li: float, lf: float,
    mnp: int, ren: int, diag: int, meas: tuple[int, int, int], ps: tuple[float, float, float],
    lw: tuple[float, float, float], punc: tuple[int, int, int], en: tuple[int, int, int],
    pr: float, pf: float, pc: float, st_i: float, st_f: float, b_it: int,
    phases: tuple[OptimizerPhaseSettings, OptimizerPhaseSettings, OptimizerPhaseSettings],
) -> EngineParameters:
    return EngineParameters(
        name=name, is_anti_aliased=aa, image_type_code=code, reduce_noise_order=noise,
        max_iterations=mx_it, lambda_pre=lp, lambda_initial=li, lambda_final=lf,
        min_num_pixels=mnp, num_iter_btwn_renum=ren, use_over_seg_diag_extr=diag,
        measurement_types=meas, prior_strengths=ps, length_penalty_weights=lw,
        do_puncture_corners=punc, is_enabled=en, perturbation_range=pr,
        puncture_flatness_thresh=pf, puncture_corner_thresh=pc,
        stat_thresh_initial=st_i, stat_thresh_final=st_f, bezier_max_iterations=b_it, phases=phases,
    )


PRESETS: dict[str, EngineParameters] = {
    "EP_CLASSIFY": _preset("EP_CLASSIFY", 0, 9, 0, 5, 1e-5, 1e-4, 0.1, 0, 1, 0, (0, 0, 0), (10.0, 10.0, 10.0), (5.0, 0.5, 0.5), (0, 1, 0), (1, 1, 1), 0.01, 0.2, 1.2, 1e-8, 0.2, 20, _ph(0, (5, 5, 5), (30, 200, 200))),
    "EP_LOGO_LOW": _preset("EP_LOGO_LOW", 0, 0, 0, 50, 1e-4, 1e-4, 1.0, 4, 1, 1, (0, 0, 0), (20.0, 20.0, 20.0), (5.0, 0.5, 0.1), (0, 1, 0), (1, 1, 1), 0.01, 0.2, 1.2, 1e-8, 0.7, 20, _ph(0, (10, 100, 100), (30, 200, 500))),
    "EP_LOGO_MED": _preset("EP_LOGO_MED", 0, 1, 0, 50, 1e-4, 1e-4, 0.5, 4, 1, 1, (0, 0, 0), (10.0, 10.0, 20.0), (5.0, 0.5, 0.1), (0, 1, 0), (1, 1, 1), 0.01, 0.2, 1.2, 1e-8, 0.6, 20, _ph(0, (10, 100, 100), (30, 200, 500))),
    "EP_LOGO_HIG": _preset("EP_LOGO_HIG", 0, 2, 0, 50, 1e-4, 1e-4, 0.1, 3, 1, 1, (0, 0, 0), (10.0, 10.0, 20.0), (5.0, 0.5, 0.1), (0, 1, 0), (1, 1, 1), 0.01, 0.2, 1.2, 1e-8, 0.5, 20, _ph(0, (10, 100, 100), (30, 200, 500))),
    "EP_LOGO_LOW_AA": _preset("EP_LOGO_LOW_AA", 1, 3, 2, 50, 1e-4, 1e-4, 1.0, 0, 5, 0, (1, 1, 1), (5.0, 5.0, 5.0), (5.0, 0.5, 0.5), (0, 1, 0), (1, 1, 1), 0.01, 0.4, 1.0, 1e-8, 0.2, 20, _ph(5, (5, 25, 25), (30, 225, 300), p2_rel=2e-5, p2_abs=0.01)),
    "EP_LOGO_MED_AA": _preset("EP_LOGO_MED_AA", 1, 4, 1, 50, 1e-4, 1e-4, 0.5, 0, 5, 0, (1, 1, 1), (1.0, 1.0, 1.0), (5.0, 0.5, 0.5), (0, 1, 0), (1, 1, 1), 0.01, 0.4, 1.0, 1e-8, 0.2, 20, _ph(5, (5, 25, 25), (30, 225, 300), p2_rel=2e-5, p2_abs=0.01)),
    "EP_LOGO_HIG_AA": _preset("EP_LOGO_HIG_AA", 1, 5, 0, 50, 1e-4, 1e-4, 0.1, 0, 5, 0, (1, 1, 1), (0.1, 0.02, 0.9), (0.5, 0.1, 0.01), (0, 1, 0), (1, 1, 1), 0.1, 0.4, 0.5, 1e-8, 0.2, 20, _ph(5, (5, 25, 25), (30, 225, 300), p2_rel=2e-5, p2_abs=0.01)),
    "EP_PHOTO_LOW": _preset("EP_PHOTO_LOW", 0, 6, 3, 100, 1e-3, 1e-3, 10.0, 2, 1, 0, (0, 0, 0), (5.0, 1.0, 1.0), (0.5, 0.5, 0.5), (0, 0, 0), (1, 0, 0), 0.01, 0.2, 1.2, 1e-4, 10.0, 10, _ph(0, (5, 5, 5), (200, 200, 200), mn_eps=1e-4, ko0=5)),
    "EP_PHOTO_MED": _preset("EP_PHOTO_MED", 0, 7, 2, 75, 1e-3, 1e-3, 1.0, 4, 1, 0, (0, 0, 0), (2.0, 1.0, 1.0), (0.5, 0.5, 0.5), (0, 0, 0), (1, 0, 0), 0.01, 0.2, 1.2, 1e-4, 3.0, 10, _ph(0, (5, 5, 5), (200, 200, 200), mn_eps=1e-4, ko0=5)),
    "EP_PHOTO_HIG": _preset("EP_PHOTO_HIG", 0, 8, 1, 50, 1e-3, 1e-3, 0.1, 7, 1, 0, (0, 0, 0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), (0, 1, 0), (1, 0, 0), 0.01, 0.2, 1.2, 1e-4, 0.5, 10, _ph(0, (5, 5, 5), (200, 200, 200), mn_eps=1e-4, ko0=5)),
}


def get_preset_by_index(index: int) -> EngineParameters:
    """Return preset P0..P9 by index."""
    return PRESETS[PRESET_NAMES[max(0, min(9, int(index)))]]


def apply_custom_sliders(
    s1_detail: float,
    s2_smoothness: float,
    is_anti_aliased: bool = True,
) -> EngineParameters:
    """Apply Stage 2 and Stage 5/6 exponential slider equations onto EP_LOGO_MED_AA."""
    base = PRESETS["EP_LOGO_MED_AA"]
    s1 = float(max(1.0, min(12.0, s1_detail)))
    s2 = float(max(1.0, min(12.0, s2_smoothness)))
    t = (s2 - 1.0) / 11.0

    lam_seg = ((12.0 - s1) + 1.0) * 0.0001
    lam_pre = 0.05 * math.exp(-0.5446785951916348 * (s1 - 1.0))

    p_min = PRIOR_MIN_AA if is_anti_aliased else PRIOR_MIN
    p_max = PRIOR_MAX_AA if is_anti_aliased else PRIOR_MAX
    l_min = LEN_MIN_AA if is_anti_aliased else LEN_MIN
    l_max = LEN_MAX_AA if is_anti_aliased else LEN_MAX

    priors = tuple(p_min[i] * ((p_max[i] / p_min[i]) ** t) for i in range(3))
    lengths = tuple(l_min[i] * ((l_max[i] / l_min[i]) ** t) for i in range(3))
    st_init = ((12.0 - s2) + 1.0) * 0.0001
    st_final = 0.1 * math.exp(-0.4816652151407306 * (s2 - 1.0))

    return replace(
        base,
        is_anti_aliased=1 if is_anti_aliased else 0,
        lambda_pre=lam_pre,
        lambda_initial=lam_seg,
        lambda_final=lam_seg,
        prior_strengths=(priors[0], priors[1], priors[2]),
        length_penalty_weights=(lengths[0], lengths[1], lengths[2]),
        stat_thresh_initial=st_init,
        stat_thresh_final=st_final,
    )


def get_profile_preset(profile_name: str, quality: int = 1) -> EngineParameters:
    """Compatibility helper mapping ('logo', 'logo_aa', 'photo') + quality (0..2) to P0..P9."""
    q = max(0, min(2, int(quality)))
    key = profile_name.strip().lower()
    if key in ("classify", "p0"):
        return PRESETS["EP_CLASSIFY"]
    if key in ("logo", "logo_non_aa"):
        return get_preset_by_index(1 + q)
    if key in ("logo_aa", "aa_logo"):
        return get_preset_by_index(4 + q)
    if key == "photo":
        return get_preset_by_index(7 + q)
    if profile_name in PRESETS:
        return PRESETS[profile_name]
    return PRESETS["EP_LOGO_MED_AA"]


def resolve_profile_config(
    profile_name: str = "logo_aa",
    quality: int = 1,
    custom_s1: float | None = None,
    custom_s2: float | None = None,
) -> EngineParameters:
    """Resolve preset or custom slider EngineParameters."""
    if custom_s1 is not None or custom_s2 is not None:
        return apply_custom_sliders(
            s1_detail=6.0 if custom_s1 is None else custom_s1,
            s2_smoothness=6.0 if custom_s2 is None else custom_s2,
            is_anti_aliased=("aa" in profile_name.lower()),
        )
    return get_profile_preset(profile_name, quality)
