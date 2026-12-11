"""Vision-distillation-ready cascading smart profile router."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from PIL import Image

from kurva_core.inference.profile_presets import ProfileName, ResolvedProfileName

RoutingSource = Literal["manual", "onnx_distilled", "heuristic"]
PROFILE_CLASSES: tuple[ResolvedProfileName, ...] = (
    "logo",
    "line_art",
    "illustration",
    "photo",
)
DEFAULT_ROUTER_ONNX = Path("models/kurva_v3/profile_router.onnx")


@dataclass(frozen=True)
class ProfileRoutingResult:
    """Structured routing output for downstream quantization and metrics logging."""

    selected_profile: ResolvedProfileName
    probabilities: dict[str, float]
    confidence: float
    source: RoutingSource
    suggested_params: dict[str, float]
    forensics: dict[str, float]


class ProfileDetectorProtocol(Protocol):
    """Protocol for pluggable profile detectors (heuristic or distilled vision model)."""

    def detect(self, image_srgb: np.ndarray) -> ProfileRoutingResult: ...


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)


def _to_oklab_small(image_srgb: np.ndarray, max_side: int = 256) -> np.ndarray:
    arr = np.asarray(image_srgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        arr = np.asarray(Image.fromarray(arr).resize((nw, nh), Image.Resampling.BILINEAR))
    srgb = arr[..., :3].astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m_ = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s_ = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _box_mean_5x5(plane: np.ndarray) -> np.ndarray:
    pad = np.pad(plane, 2, mode="edge")
    acc = np.zeros_like(plane, dtype=np.float32)
    h, w = plane.shape
    for dy in range(5):
        for dx in range(5):
            acc += pad[dy : dy + h, dx : dx + w]
    return acc / 25.0


class OnnxProfileDetector:
    """Optional distilled vision router backed by models/kurva_v3/profile_router.onnx."""

    def __init__(self, model_path: Path | str = DEFAULT_ROUTER_ONNX) -> None:
        self.model_path = Path(model_path)
        self._session = None

    def is_available(self) -> bool:
        return self.model_path.exists()

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if not self.model_path.exists():
            return False
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            return True
        except Exception:
            return False

    def try_detect(self, image_srgb: np.ndarray) -> ProfileRoutingResult | None:
        if not self._ensure_session() or self._session is None:
            return None
        arr = np.asarray(image_srgb)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        resized = np.asarray(
            Image.fromarray(arr[..., :3]).resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        tensor = np.transpose(resized / 255.0, (2, 0, 1))[None, ...]
        input_name = self._session.get_inputs()[0].name
        logits = np.asarray(self._session.run(None, {input_name: tensor})[0], dtype=np.float32)
        probs = _softmax(logits.reshape(-1)[:4])
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(PROFILE_CLASSES)}
        best_idx = int(np.argmax(probs))
        return ProfileRoutingResult(
            selected_profile=PROFILE_CLASSES[best_idx],
            probabilities=prob_map,
            confidence=float(probs[best_idx]),
            source="onnx_distilled",
            suggested_params={},
            forensics={"onnx_max_prob": float(probs[best_idx])},
        )

    def detect(self, image_srgb: np.ndarray) -> ProfileRoutingResult:
        res = self.try_detect(image_srgb)
        if res is not None:
            return res
        return HeuristicProfileDetector().detect(image_srgb)


class HeuristicProfileDetector:
    """Active-region local spatial-chromatic forensics detector."""

    def detect(self, image_srgb: np.ndarray) -> ProfileRoutingResult:
        oklab = _to_oklab_small(image_srgb, max_side=256)
        gx = np.diff(oklab, axis=1, prepend=oklab[:, :1, :])
        gy = np.diff(oklab, axis=0, prepend=oklab[:1, :, :])
        grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

        border = np.concatenate(
            [oklab[:2].reshape(-1, 3), oklab[-2:].reshape(-1, 3)], axis=0
        )
        bg_color = np.median(border, axis=0)
        bg_dist = np.linalg.norm(oklab - bg_color[None, None, :], axis=-1)
        bg_mask = (bg_dist < 0.045) & (grad < 0.025)
        active = ~bg_mask
        active_ratio = float(np.mean(active))
        if active_ratio < 0.03:
            active = np.ones(oklab.shape[:2], dtype=bool)
            active_ratio = 1.0

        act_lab = oklab[active]
        act_grad = grad[active]
        ramp_frac = float(np.mean((act_grad > 0.008) & (act_grad <= 0.06)))
        step_frac = float(np.mean(act_grad > 0.08))
        plateau_mask = act_grad <= 0.015
        plateau_frac = float(np.mean(plateau_mask))
        ramp_to_step = ramp_frac / (step_frac + 0.02)

        bins_16 = np.unique(np.round(act_lab * 16.0).astype(np.int32), axis=0).shape[0]
        bins_10 = np.unique(np.round(act_lab * 10.0).astype(np.int32), axis=0).shape[0]
        plat_lab = act_lab[plateau_mask] if np.any(plateau_mask) else act_lab
        plat_bins_10 = np.unique(np.round(plat_lab * 10.0).astype(np.int32), axis=0).shape[0]
        l_dev = np.abs(oklab[..., 0] - _box_mean_5x5(oklab[..., 0]))
        filament_density = float(np.mean(l_dev[active] > 0.06))
        chroma_std = float(np.std(act_lab[:, 1]) + np.std(act_lab[:, 2]))

        photo_score = (
            4.0 * ramp_frac
            + 0.55 * min(ramp_to_step, 8.0)
            + 0.035 * min(float(bins_16), 140.0)
            + 1.6 * filament_density * (1.0 if ramp_to_step > 1.5 else 0.0)
        )
        logo_score = (
            2.8 * plateau_frac
            + 2.4 * step_frac
            + (2.4 if plat_bins_10 <= 5 else 0.0)
            - 2.2 * max(0.0, ramp_frac - 0.25)
            - 0.05 * max(0.0, float(plat_bins_10) - 6.0)
        )
        line_score = (
            2.2 * plateau_frac
            + 2.8 * filament_density
            + (1.8 if (plat_bins_10 <= 4 and active_ratio < 0.40) else 0.0)
            - 3.5 * ramp_frac
            - 2.0 * chroma_std
        )
        illus_score = (
            1.4 * plateau_frac
            + 1.0 * ramp_frac
            + (1.2 if (plat_bins_10 > 5 and bins_16 <= 60 and ramp_to_step <= 1.8) else 0.0)
            + 1.5 * chroma_std
        )

        logits = np.array([logo_score, line_score, illus_score, photo_score], dtype=np.float32)
        probs = _softmax(logits)
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(PROFILE_CLASSES)}
        best_idx = int(np.argmax(probs))
        forensics = {
            "active_ratio": round(active_ratio, 4),
            "ramp_fraction": round(ramp_frac, 4),
            "step_fraction": round(step_frac, 4),
            "plateau_fraction": round(plateau_frac, 4),
            "ramp_to_step": round(ramp_to_step, 4),
            "active_bins_16": float(bins_16),
            "active_bins_10": float(bins_10),
            "plateau_bins_10": float(plat_bins_10),
            "filament_density": round(filament_density, 4),
            "chroma_std": round(chroma_std, 4),
        }
        return ProfileRoutingResult(
            selected_profile=PROFILE_CLASSES[best_idx],
            probabilities=prob_map,
            confidence=float(probs[best_idx]),
            source="heuristic",
            suggested_params={},
            forensics=forensics,
        )


class SmartProfileRouter:
    """Cascading router: manual override -> distilled ONNX -> active-region forensics."""

    def __init__(
        self,
        onnx_detector: OnnxProfileDetector | None = None,
        heuristic_detector: HeuristicProfileDetector | None = None,
        onnx_min_confidence: float = 0.60,
    ) -> None:
        self.onnx_detector = onnx_detector or OnnxProfileDetector()
        self.heuristic_detector = heuristic_detector or HeuristicProfileDetector()
        self.onnx_min_confidence = float(onnx_min_confidence)

    def route(
        self, image_srgb: np.ndarray, profile: ProfileName = "auto"
    ) -> ProfileRoutingResult:
        """Route an image to the optimal vectorization profile."""
        if profile != "auto":
            probs = {cls: (1.0 if cls == profile else 0.0) for cls in PROFILE_CLASSES}
            return ProfileRoutingResult(
                selected_profile=profile,
                probabilities=probs,
                confidence=1.0,
                source="manual",
                suggested_params={},
                forensics={},
            )

        onnx_res = self.onnx_detector.try_detect(image_srgb)
        if onnx_res is not None and onnx_res.confidence >= self.onnx_min_confidence:
            return onnx_res

        return self.heuristic_detector.detect(image_srgb)
