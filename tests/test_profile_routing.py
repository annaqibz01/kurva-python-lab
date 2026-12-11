"""Unit and regression tests for smart profile routing and extremum-anchored quantization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from kurva_core.inference.oklab_quantizer import quantize_image_oklab
from kurva_core.inference.profile_presets import get_profile_preset, resolve_profile_config
from kurva_core.inference.profile_router import OnnxProfileDetector, SmartProfileRouter
from kurva_eval.real_image_eval import run_ab_evaluation
from scripts.eval_real_image import build_parser


def _make_studio_portrait_fixture(size: int = 128) -> np.ndarray:
    """Create synthetic studio portrait: ~75% green backdrop + shaded face + dark hair/pupils."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = 42
    img[..., 1] = 148
    img[..., 2] = 28

    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.52
    rx, ry = size * 0.24, size * 0.30
    face_dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    face_mask = face_dist <= 1.0
    shade = np.clip(1.0 - 0.35 * ((xx - cx) / rx) ** 2 - 0.25 * ((yy - cy) / ry), 0.55, 1.0)
    img[face_mask, 0] = np.clip(222 * shade[face_mask], 0, 255).astype(np.uint8)
    img[face_mask, 1] = np.clip(174 * shade[face_mask], 0, 255).astype(np.uint8)
    img[face_mask, 2] = np.clip(146 * shade[face_mask], 0, 255).astype(np.uint8)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    # Thin dark hair cap
    draw.arc(
        [int(cx - rx), int(cy - ry), int(cx + rx), int(cy - ry * 0.1)],
        start=180,
        end=360,
        fill=(18, 16, 15),
        width=4,
    )
    # Thin dark eyebrows and pupils
    draw.line(
        [(int(cx - 14), int(cy - 8)), (int(cx - 5), int(cy - 10))],
        fill=(22, 18, 16),
        width=2,
    )
    draw.line(
        [(int(cx + 5), int(cy - 10)), (int(cx + 14), int(cy - 8))],
        fill=(22, 18, 16),
        width=2,
    )
    draw.ellipse([int(cx - 11), int(cy - 4), int(cx - 7), int(cy)], fill=(12, 10, 10))
    draw.ellipse([int(cx + 7), int(cy - 4), int(cx + 11), int(cy)], fill=(12, 10, 10))
    return np.asarray(pil, dtype=np.uint8)


def _make_nested_aa_logo(size: int = 128) -> np.ndarray:
    """Create anti-aliased 2-color nested logo on black background."""
    pil = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(pil)
    draw.rounded_rectangle([18, 22, 110, 106], radius=16, fill=(252, 252, 252))
    draw.rectangle([32, 40, 62, 88], fill=(4, 4, 4))
    draw.ellipse([40, 50, 54, 78], fill=(252, 252, 252))
    draw.polygon([(70, 88), (82, 42), (96, 88), (86, 88), (82, 66), (78, 88)], fill=(4, 4, 4))
    return np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.uint8)


def test_studio_portrait_routes_to_photo_and_preserves_dark_features() -> None:
    portrait = _make_studio_portrait_fixture(128)
    router = SmartProfileRouter()
    routing = router.route(portrait, profile="auto")

    assert routing.selected_profile == "photo"
    assert routing.source == "heuristic"
    assert routing.confidence > 0.30

    cfg = resolve_profile_config(routing)
    q_res = quantize_image_oklab(portrait, profile_config=cfg)
    palette = q_res.palette_srgb
    dark_entries = palette[np.mean(palette, axis=1) < 55.0]
    assert len(dark_entries) >= 1, f"Expected dark hair/pupil cluster in palette: {palette}"


def test_nested_aa_logo_routes_to_logo_and_keeps_clean_colors() -> None:
    logo = _make_nested_aa_logo(128)
    router = SmartProfileRouter()
    routing = router.route(logo, profile="auto")

    assert routing.selected_profile == "logo"
    assert routing.source == "heuristic"

    cfg = resolve_profile_config(routing, overrides={"max_colors": 2})
    q_res = quantize_image_oklab(logo, profile_config=cfg)
    assert q_res.palette_srgb.shape[0] == 2


def test_manual_override_and_onnx_detector_fallback(tmp_path: Path) -> None:
    portrait = _make_studio_portrait_fixture(96)
    missing_onnx = tmp_path / "missing_profile_router.onnx"
    detector = OnnxProfileDetector(model_path=missing_onnx)
    assert not detector.is_available()
    assert detector.try_detect(portrait) is None

    router = SmartProfileRouter(onnx_detector=detector)
    manual = router.route(portrait, profile="photo")
    assert manual.source == "manual"
    assert manual.confidence == 1.0
    assert manual.selected_profile == "photo"

    cfg = resolve_profile_config(manual, overrides={"max_colors": 16})
    assert cfg.max_colors == 16
    assert cfg.extremum_anchoring is True
    assert cfg.allow_primitive_snap is False

    parser = build_parser()
    args = parser.parse_args(["--image", "x.png", "--profile", "photo", "--max-colors", "16"])
    assert args.profile == "photo"
    assert args.max_colors == 16


def test_eval_records_routing_metadata_in_metrics(tmp_path: Path) -> None:
    img_path = tmp_path / "portrait.png"
    out_dir = tmp_path / "out"
    Image.fromarray(_make_studio_portrait_fixture(96)).save(img_path)

    metrics = run_ab_evaluation(img_path, out_dir=out_dir, max_iters=1, profile="auto")
    assert "routing" in metrics
    assert metrics["routing"]["selected_profile"] == "photo"
    assert "forensics" in metrics["routing"]
    assert (out_dir / "metrics.json").exists()
    assert get_profile_preset("photo").extremum_anchoring is True
