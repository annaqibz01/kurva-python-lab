"""Stage 1 ParameterClassifier: 20-feature extractor and clean-room profile router."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kurva_core.color.signal import EdgeImage, SignalImage, compute_edge_image, compute_signal_image
from kurva_core.inference.profile_presets import EngineParameters, get_profile_preset

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ProfileClassification:
    """Result of Stage 1 image profile routing."""

    profile: str
    quality: int
    features: tuple[float, ...]
    preset: EngineParameters


def _compute_edge_profile(image_f: FloatArray) -> tuple[float, float, float]:
    """Compute 6-pixel horizontal/vertical edge profile features p[2], p[3], p[4]."""
    rgb = image_f[..., :3]
    luma = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    h, w = luma.shape
    taps = np.zeros(5, dtype=np.float64)
    count = 0

    for axis_img in (luma, luma.T):
        ah, aw = axis_img.shape
        if aw < 6:
            continue
        diffs = np.abs(axis_img[:, 1:] - axis_img[:, :-1])
        center_jump = diffs[:, 2 : aw - 3]
        mask = center_jump > 0.1
        if not np.any(mask):
            continue
        ys, xs = np.where(mask)
        for y, x in zip(ys[:2048], xs[:2048]):
            win = diffs[y, x : x + 5]
            s = float(np.sum(win))
            if s > 1e-9:
                taps += win / s
                count += 1

    if count == 0:
        return (0.0, 0.0, 1.0)
    taps /= float(count)
    return (
        float(0.5 * (taps[0] + taps[4])),
        float(0.5 * (taps[1] + taps[3])),
        float(taps[2]),
    )


def extract_20_profile_features(
    image_f: FloatArray,
    signal_img: SignalImage | None = None,
    edge_img: EdgeImage | None = None,
    labels: NDArray[np.int32] | None = None,
) -> list[float]:
    """Extract the 20 geometric and spectral profile features p[0..19]."""
    arr = np.asarray(image_f, dtype=np.float64)
    h, w = arr.shape[:2]
    n_px = float(max(1, h * w))

    sig = compute_signal_image(arr) if signal_img is None else signal_img
    edge = compute_edge_image(arr) if edge_img is None else edge_img

    p0 = float(np.sqrt(max(0.0, float(np.mean(sig.map1)))))
    p1 = float(np.sqrt(max(0.0, float(np.mean(sig.map2)))))
    p2, p3, p4 = _compute_edge_profile(arr)

    if labels is None:
        quant = np.rint(np.clip(arr[..., :3], 0.0, 1.0) * 15.0).astype(np.int32)
        labels_eff = quant[..., 0] * 256 + quant[..., 1] * 16 + quant[..., 2]
    else:
        labels_eff = labels

    is_bnd = np.zeros((h, w), dtype=bool)
    if h > 1:
        diff_v = labels_eff[1:, :] != labels_eff[:-1, :]
        is_bnd[1:, :] |= diff_v
        is_bnd[:-1, :] |= diff_v
    if w > 1:
        diff_h = labels_eff[:, 1:] != labels_eff[:, :-1]
        is_bnd[:, 1:] |= diff_h
        is_bnd[:, :-1] |= diff_h

    err_map = edge.edge_map_f
    err_b = float(np.sum(err_map[is_bnd])) if np.any(is_bnd) else 0.0
    err_i = float(np.sum(err_map[~is_bnd])) if np.any(~is_bnd) else 0.0
    p5 = err_b / max(err_i + err_b, 1e-9)
    p6 = float(np.mean(err_map))
    p7 = float(np.mean(err_map[is_bnd])) if np.any(is_bnd) else 0.0
    p8 = float(np.mean(err_map[~is_bnd])) if np.any(~is_bnd) else 0.0

    num_segs = float(len(np.unique(labels_eff)))
    p9 = n_px
    p10 = num_segs
    p11 = num_segs / n_px
    p12 = num_segs / float(np.sqrt(n_px))

    u8_rgb = np.rint(np.clip(arr[..., :3], 0.0, 1.0) * 255.0).astype(np.uint32)
    packed = (u8_rgb[..., 0] << 16) | (u8_rgb[..., 1] << 8) | u8_rgb[..., 2]
    p13 = float(len(np.unique(packed)))

    flat_luma = (0.3 * arr[..., 0] + 0.59 * arr[..., 1] + 0.11 * arr[..., 2]).ravel()
    centered = flat_luma - float(np.mean(flat_luma))
    mu2 = float(np.mean(centered * centered))
    mu4 = float(np.mean(centered * centered * centered * centered))
    p14 = (mu4 / max(mu2 * mu2, 1e-12)) - 3.0 if mu2 > 1e-9 else 0.0
    p15 = mu2
    p16 = mu4

    hist_bins = np.rint(np.clip(arr[..., :3], 0.0, 1.0) * 15.0).astype(np.int32)
    h_idx = (hist_bins[..., 0] * 256 + hist_bins[..., 1] * 16 + hist_bins[..., 2]).ravel()
    weights = edge.edge_weights.ravel()
    tot_wt = max(float(np.sum(weights)), 1e-9)
    bin_wts = np.bincount(h_idx, weights=weights, minlength=4096)
    peak_mask = bin_wts >= 2.0
    top_wt = float(np.sum(bin_wts[peak_mask]))
    p17 = max(0.0, (tot_wt - top_wt) / tot_wt)
    p18 = float(np.mean(sig.map1 > 0.02))
    p19 = float(np.mean(sig.map2 > 0.005))

    return [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18, p19]


def classify_image_profile(features: list[float], ext: str = ".png") -> tuple[str, int]:
    """Clean-room image profile classifier mapping 20 features to (profile, quality)."""
    _ = ext.lower()
    p0, p1, p2, p3, p4, p5, _p6, p7, p8, p9, _p10, p11, _p12, p13, _p14, p15, _p16, p17, p18, _p19 = features

    # Photographic content: high color count, broad gradient energy, high interior error
    if p13 > 2048.0 and (p8 > 0.002 or p17 > 0.25 or p18 > 0.08):
        quality = 2 if p9 < 250_000.0 and p7 > 0.003 else 1
        return ("photo", quality)

    # Sharp non-AA logos: crisp center step (p4 high, low skirt p2+p3) and low unique colors
    if p4 >= 0.85 and p2 < 0.03 and p3 < 0.08 and p13 <= 256.0:
        quality = 2 if p11 < 0.02 else 1
        return ("logo", quality)

    # Anti-aliased logos and illustrations
    if p13 <= 4096.0 or p5 >= 0.65 or p15 < 0.12:
        if p0 < 0.18 and p1 < 0.02 and p13 <= 64.0:
            return ("logo_aa", 0)
        quality = 2 if (p7 >= 0.002 or p13 >= 128.0) else 1
        return ("logo_aa", quality)

    return ("photo", 1)


class SmartProfileRouter:
    """Stage 1 router selecting EngineParameters from image features."""

    def route(
        self,
        image_f: FloatArray,
        ext: str = ".png",
        quality_override: int | None = None,
    ) -> ProfileClassification:
        """Analyze image_f and return routed profile and EngineParameters."""
        feats = extract_20_profile_features(image_f)
        profile, quality = classify_image_profile(feats, ext=ext)
        if quality_override is not None:
            quality = max(0, min(2, int(quality_override)))
        preset = get_profile_preset(profile, quality)
        return ProfileClassification(
            profile=profile,
            quality=quality,
            features=tuple(feats),
            preset=preset,
        )


class OnnxProfileDetector(SmartProfileRouter):
    """Compatibility wrapper for profile routing."""
