"""Numba-accelerated O(N) local-stencil energy and analytic gradient kernels for Stage 3."""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True)
def _bilinear_scalar_and_grad(
    arr: np.ndarray, x: float, y: float
) -> tuple[float, float, float]:
    """Sample a 2D array with bilinear interpolation and its spatial (dx, dy) gradient."""
    h, w = arr.shape[0], arr.shape[1]
    xc = x - 0.5
    yc = y - 0.5
    gx_mask = 1.0
    gy_mask = 1.0
    if xc < 0.0:
        xc = 0.0
        gx_mask = 0.0
    elif xc > float(w - 1) - 1e-6:
        xc = float(w - 1) - 1e-6
        gx_mask = 0.0
    if yc < 0.0:
        yc = 0.0
        gy_mask = 0.0
    elif yc > float(h - 1) - 1e-6:
        yc = float(h - 1) - 1e-6
        gy_mask = 0.0

    x0 = int(np.floor(xc))
    y0 = int(np.floor(yc))
    x1 = x0 + 1 if x0 + 1 < w else w - 1
    y1 = y0 + 1 if y0 + 1 < h else h - 1
    fx = xc - float(x0)
    fy = yc - float(y0)

    v00 = arr[y0, x0]
    v10 = arr[y0, x1]
    v01 = arr[y1, x0]
    v11 = arr[y1, x1]

    val = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
    dv_dx = ((1.0 - fy) * (v10 - v00) + fy * (v11 - v01)) * gx_mask
    dv_dy = ((1.0 - fx) * (v01 - v00) + fx * (v11 - v10)) * gy_mask
    return val, dv_dx, dv_dy


@numba.njit(cache=True)
def _bilinear_rgb_and_grad(
    lin: np.ndarray,
    x: float,
    y: float,
    nx: float,
    ny: float,
    target_mid: np.ndarray,
) -> tuple[float, float]:
    """Compute squared RGB residual to target_mid and its directional derivative along (nx, ny)."""
    h, w = lin.shape[0], lin.shape[1]
    xc = x - 0.5
    yc = y - 0.5
    gx_mask = 1.0
    gy_mask = 0.0
    if xc < 0.0:
        xc = 0.0
        gx_mask = 0.0
    elif xc > float(w - 1) - 1e-6:
        xc = float(w - 1) - 1e-6
        gx_mask = 0.0
    if yc < 0.0:
        yc = 0.0
    elif yc > float(h - 1) - 1e-6:
        yc = float(h - 1) - 1e-6
    else:
        gy_mask = 1.0

    x0 = int(np.floor(xc))
    y0 = int(np.floor(yc))
    x1 = x0 + 1 if x0 + 1 < w else w - 1
    y1 = y0 + 1 if y0 + 1 < h else h - 1
    fx = xc - float(x0)
    fy = yc - float(y0)

    sq_err = 0.0
    d_sq_dd = 0.0
    for c in range(3):
        v00 = lin[y0, x0, c]
        v10 = lin[y0, x1, c]
        v01 = lin[y1, x0, c]
        v11 = lin[y1, x1, c]
        val = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
        dx = ((1.0 - fy) * (v10 - v00) + fy * (v11 - v01)) * gx_mask
        dy = ((1.0 - fx) * (v01 - v00) + fx * (v11 - v10)) * gy_mask
        diff = val - target_mid[c]
        sq_err += diff * diff
        d_sq_dd += 2.0 * diff * (dx * nx + dy * ny)
    return sq_err, d_sq_dd


@numba.njit(cache=True)
def chain_energy_and_grad(
    d: np.ndarray,
    pts: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    udf: np.ndarray,
    lin: np.ndarray,
    target_mid: np.ndarray,
    contrast_sq: float,
    fairness_w: float,
    closed: bool,
) -> tuple[float, np.ndarray]:
    """Evaluate O(N) local-stencil energy and exact analytic gradient for Sub-Solver 3A."""
    n = d.shape[0]
    grad = np.zeros(n, dtype=np.float64)
    loss = 0.0
    use_rgb = contrast_sq > 1e-4
    inv_c2 = 4.0 / contrast_sq if use_rgb else 0.0

    for i in range(n):
        nx = normals[i, 0]
        ny = normals[i, 1]
        cx = pts[i, 0] + d[i] * nx
        cy = pts[i, 1] + d[i] * ny
        wi = weights[i]

        u_val, ux, uy = _bilinear_scalar_and_grad(udf, cx, cy)
        loss += 0.5 * wi * u_val * u_val
        grad[i] += wi * u_val * (ux * nx + uy * ny)

        if use_rgb:
            sq_err, d_sq = _bilinear_rgb_and_grad(lin, cx, cy, nx, ny, target_mid)
            w_rgb = inv_c2 * wi
            loss += w_rgb * sq_err
            grad[i] += w_rgb * d_sq

    if closed and n >= 3:
        for j in range(n):
            jm1 = n - 1 if j == 0 else j - 1
            jp1 = 0 if j == n - 1 else j + 1
            lap = d[jp1] - 2.0 * d[j] + d[jm1]
            loss += 0.5 * fairness_w * lap * lap
            fl = fairness_w * lap
            grad[jm1] += fl
            grad[j] -= 2.0 * fl
            grad[jp1] += fl
    elif not closed and n >= 3:
        for j in range(1, n - 1):
            lap = d[j + 1] - 2.0 * d[j] + d[j - 1]
            loss += 0.5 * fairness_w * lap * lap
            fl = fairness_w * lap
            grad[j - 1] += fl
            grad[j] -= 2.0 * fl
            grad[j + 1] += fl

    return loss, grad


@numba.njit(cache=True)
def cubic_stencil_energy_and_grad(
    ctrl: np.ndarray,
    udf: np.ndarray,
    weights: np.ndarray,
    n_samples: int,
) -> tuple[float, np.ndarray]:
    """Evaluate O(K) local-stencil UDF energy and gradient w.r.t. 4 cubic Bezier points."""
    grad = np.zeros((4, 2), dtype=np.float64)
    loss = 0.0
    m = max(n_samples, 4)
    for k in range(m):
        t = float(k) / float(m - 1)
        mt = 1.0 - t
        b0 = mt * mt * mt
        b1 = 3.0 * mt * mt * t
        b2 = 3.0 * mt * t * t
        b3 = t * t * t
        px = b0 * ctrl[0, 0] + b1 * ctrl[1, 0] + b2 * ctrl[2, 0] + b3 * ctrl[3, 0]
        py = b0 * ctrl[0, 1] + b1 * ctrl[1, 1] + b2 * ctrl[2, 1] + b3 * ctrl[3, 1]
        u_val, ux, uy = _bilinear_scalar_and_grad(udf, px, py)
        wk = weights[min(k, weights.shape[0] - 1)]
        loss += 0.5 * wk * u_val * u_val
        gx = wk * u_val * ux
        gy = wk * u_val * uy
        grad[0, 0] += b0 * gx
        grad[0, 1] += b0 * gy
        grad[1, 0] += b1 * gx
        grad[1, 1] += b1 * gy
        grad[2, 0] += b2 * gx
        grad[2, 1] += b2 * gy
        grad[3, 0] += b3 * gx
        grad[3, 1] += b3 * gy
    return loss, grad


@numba.njit(cache=True)
def bilinear_sample_2d(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast Numba 2D bilinear sampler at (xs, ys)."""
    n = xs.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        val, _, _ = _bilinear_scalar_and_grad(arr, xs[i], ys[i])
        out[i] = val
    return out


__all__ = [
    "bilinear_sample_2d",
    "chain_energy_and_grad",
    "cubic_stencil_energy_and_grad",
]
