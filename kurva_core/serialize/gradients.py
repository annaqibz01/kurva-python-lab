"""Stage 4: Linear/radial gradient fitting and translucent gradient peeling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kurva_core.serialize.mumford_shah import GradientStop, mumford_shah_1d_stops


@dataclass(frozen=True, slots=True)
class LinearGradientDef:
    """User-space SVG <linearGradient> definition."""

    grad_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    stops: list[GradientStop]


@dataclass(frozen=True, slots=True)
class RadialGradientDef:
    """User-space SVG <radialGradient> definition."""

    grad_id: str
    cx: float
    cy: float
    r: float
    fx: float
    fy: float
    stops: list[GradientStop]


GradientDef = LinearGradientDef | RadialGradientDef


@dataclass(slots=True)
class FaceFill:
    """Recovered base fill/gradient and up to two peeled translucent gradient layers."""

    base_color: tuple[float, float, float]
    base_gradient: GradientDef | None = None
    overlays: list[GradientDef] = field(default_factory=list)


def _fit_linear_candidate(
    xs: np.ndarray,
    ys: np.ndarray,
    colors: np.ndarray,
    oklab_img: np.ndarray,
    grad_id: str,
) -> tuple[LinearGradientDef, np.ndarray, float]:
    """Fit dominant linear gradient via Oklab structure tensor + 1D Mumford-Shah."""
    gx = np.zeros_like(xs)
    gy = np.zeros_like(ys)
    h, w = oklab_img.shape[:2]
    ix = np.clip(xs.astype(np.int32), 1, max(1, w - 2))
    iy = np.clip(ys.astype(np.int32), 1, max(1, h - 2))
    for c in range(3):
        wt = 1.0 if c == 0 else 0.7
        gx += wt * (oklab_img[iy, ix + 1, c] - oklab_img[iy, ix - 1, c])
        gy += wt * (oklab_img[iy + 1, ix, c] - oklab_img[iy - 1, ix, c])

    s_xx = float(np.sum(gx * gx))
    s_xy = float(np.sum(gx * gy))
    s_yy = float(np.sum(gy * gy))
    _, eigvecs = np.linalg.eigh(np.array([[s_xx, s_xy], [s_xy, s_yy]], dtype=np.float64))
    dx, dy = float(eigvecs[0, 1]), float(eigvecs[1, 1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        dx, dy = 1.0, 0.0

    proj = xs * dx + ys * dy
    p_min, p_max = float(np.min(proj)), float(np.max(proj))
    span = max(p_max - p_min, 1.0)
    u = np.clip((proj - p_min) / span, 0.0, 1.0)
    stops, pred = mumford_shah_1d_stops(u, colors)

    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    c_proj = cx * dx + cy * dy
    x1, y1 = cx + (p_min - c_proj) * dx, cy + (p_min - c_proj) * dy
    x2, y2 = cx + (p_max - c_proj) * dx, cy + (p_max - c_proj) * dy
    err = float(np.mean(np.sum((colors - pred) ** 2, axis=1)))
    g = LinearGradientDef(grad_id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops)
    return g, pred, err


def _fit_radial_candidate(
    xs: np.ndarray,
    ys: np.ndarray,
    colors: np.ndarray,
    grad_id: str,
) -> tuple[RadialGradientDef, np.ndarray, float]:
    """Fit radial gradient candidate by minimizing focus alignment residual."""
    l_vals = colors[:, 0]
    ext_idx = int(np.argmax(np.abs(l_vals - float(np.median(l_vals)))))
    cx, cy = float(xs[ext_idx]), float(ys[ext_idx])
    dist = np.hypot(xs - cx, ys - cy)
    r = max(float(np.max(dist)), 1.0)
    u = np.clip(dist / r, 0.0, 1.0)
    stops, pred = mumford_shah_1d_stops(u, colors)
    err = float(np.mean(np.sum((colors - pred) ** 2, axis=1)))
    g = RadialGradientDef(grad_id=grad_id, cx=cx, cy=cy, r=r, fx=cx, fy=cy, stops=stops)
    return g, pred, err


def _try_peel_translucent(
    xs: np.ndarray,
    ys: np.ndarray,
    colors: np.ndarray,
    oklab_img: np.ndarray,
    grad_id: str,
) -> tuple[tuple[float, float, float], LinearGradientDef | None, float]:
    """Peel a translucent shadow/highlight gradient over a uniform base albedo."""
    l_vals = colors[:, 0]
    q_hi = float(np.percentile(l_vals, 90))
    lit_col = np.median(colors[l_vals >= q_hi - 0.01], axis=0)
    lit_tuple = (float(lit_col[0]), float(lit_col[1]), float(lit_col[2]))

    if float(np.max(np.abs(lit_col[0] - l_vals))) < 0.04:
        return lit_tuple, None, float("inf")

    lin_cand, _pred, _ = _fit_linear_candidate(xs, ys, colors, oklab_img, grad_id)
    trans_stops: list[GradientStop] = []
    denom = max(abs(float(lit_col[0])), 0.15)
    for s in lin_cand.stops:
        alpha = float(np.clip(abs(float(lit_col[0]) - s.color_oklab[0]) / denom, 0.0, 0.92))
        stop_col = (0.0, 0.0, 0.0) if s.color_oklab[0] <= lit_col[0] else (1.0, 0.0, 0.0)
        trans_stops.append(GradientStop(offset=s.offset, color_oklab=stop_col, opacity=alpha))
    overlay = LinearGradientDef(
        grad_id=grad_id,
        x1=lin_cand.x1,
        y1=lin_cand.y1,
        x2=lin_cand.x2,
        y2=lin_cand.y2,
        stops=trans_stops,
    )
    dx = lin_cand.x2 - lin_cand.x1
    dy = lin_cand.y2 - lin_cand.y1
    span2 = max(dx * dx + dy * dy, 1.0)
    u = np.clip(((xs - lin_cand.x1) * dx + (ys - lin_cand.y1) * dy) / span2, 0.0, 1.0)
    offs = np.array([s.offset for s in trans_stops], dtype=np.float64)
    alphas = np.interp(u, offs, np.array([s.opacity for s in trans_stops], dtype=np.float64))
    scols = np.array([s.color_oklab for s in trans_stops], dtype=np.float64)
    ov_col = np.column_stack([np.interp(u, offs, scols[:, c]) for c in range(3)])
    pred_peel = (1.0 - alphas[:, None]) * lit_col[None, :] + alphas[:, None] * ov_col
    err = float(np.mean(np.sum((colors - pred_peel) ** 2, axis=1)))
    return lit_tuple, overlay, err


def analyze_face_fills(
    labels: np.ndarray,
    oklab_img: np.ndarray,
    face_ids: list[int],
    flat_var_thresh: float = 1.5e-4,
) -> dict[int, FaceFill]:
    """Analyze each DCEL face for flat fill vs linear/radial gradient and peeling."""
    fills: dict[int, FaceFill] = {}
    for fid in face_ids:
        mask = labels == fid
        if int(np.sum(mask)) < 4:
            fills[fid] = FaceFill(base_color=(0.0, 0.0, 0.0))
            continue
        # Erode by 1 px when possible to avoid boundary/background pixel contamination
        eroded = mask.copy()
        eroded[1:, :] &= mask[:-1, :]
        eroded[:-1, :] &= mask[1:, :]
        eroded[:, 1:] &= mask[:, :-1]
        eroded[:, :-1] &= mask[:, 1:]
        use_mask = eroded if int(np.sum(eroded)) >= 16 else mask
        ys_i, xs_i = np.nonzero(use_mask)
        xs = xs_i.astype(np.float64) + 0.5
        ys = ys_i.astype(np.float64) + 0.5
        colors = oklab_img[ys_i, xs_i].astype(np.float64)
        med = np.median(colors, axis=0)
        base_col = (float(med[0]), float(med[1]), float(med[2]))
        err_flat = float(np.mean(np.sum((colors - med[None, :]) ** 2, axis=1)))
        if err_flat <= flat_var_thresh:
            fills[fid] = FaceFill(base_color=base_col)
            continue

        n_pix = float(colors.shape[0])
        mdl_flat = n_pix * err_flat + 4.0
        lin_g, _, err_lin = _fit_linear_candidate(xs, ys, colors, oklab_img, f"grad_lin_{fid}")
        rad_g, _, err_rad = _fit_radial_candidate(xs, ys, colors, f"grad_rad_{fid}")
        mdl_lin = n_pix * err_lin + 1.5 * len(lin_g.stops)
        mdl_rad = n_pix * err_rad + 2.0 * len(rad_g.stops)

        lit_col, ov_g, err_peel = _try_peel_translucent(xs, ys, colors, oklab_img, f"grad_ov_{fid}")
        mdl_peel = (
            n_pix * err_peel + 1.5 * len(ov_g.stops) + 4.0 if ov_g is not None else float("inf")
        )

        if (
            ov_g is not None
            and mdl_peel <= min(mdl_lin, mdl_rad) * 1.05
            and err_peel < err_flat * 0.35
        ):
            fills[fid] = FaceFill(base_color=lit_col, base_gradient=None, overlays=[ov_g])
        elif mdl_rad < mdl_lin and mdl_rad < mdl_flat:
            fills[fid] = FaceFill(base_color=base_col, base_gradient=rad_g)
        elif mdl_lin < mdl_flat:
            fills[fid] = FaceFill(base_color=base_col, base_gradient=lin_g)
        else:
            fills[fid] = FaceFill(base_color=base_col)
    return fills


__all__ = [
    "FaceFill",
    "GradientDef",
    "GradientStop",
    "LinearGradientDef",
    "RadialGradientDef",
    "analyze_face_fills",
]
