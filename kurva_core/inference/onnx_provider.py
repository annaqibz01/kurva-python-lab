"""ONNX Runtime hybrid perception field provider with manifest schema validation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from kurva_core.color.spaces import preprocess_dual_space
from kurva_core.fields.schema import (
    CHANNEL_NAMES,
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    FieldTensorSpec,
)


@runtime_checkable
class OnnxRunner(Protocol):
    """Duck-typed callable interface for ONNX inference or deterministic test mocks."""

    def __call__(self, inputs: np.ndarray) -> np.ndarray: ...


class _OrtSessionAdapter:
    """Adapter wrapping an onnxruntime.InferenceSession as an OnnxRunner."""

    def __init__(self, session: Any) -> None:
        self._session = session
        inp = session.get_inputs()[0]
        self._input_name: str = inp.name
        c_dim = inp.shape[1] if len(inp.shape) == 4 else None
        self._input_channels: int | None = c_dim if isinstance(c_dim, int) else None

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        if self._input_channels == 6 and inputs.shape[1] == 3:
            hwc = np.transpose(inputs, (0, 2, 3, 1))
            feats = [
                np.concatenate([d.linear_rgb, d.oklab], axis=-1)
                for d in (preprocess_dual_space(x) for x in hwc)
            ]
            inputs = np.ascontiguousarray(
                np.transpose(np.stack(feats, axis=0), (0, 3, 1, 2)), dtype=np.float32
            )
        outputs = self._session.run(None, {self._input_name: inputs})
        return np.asarray(outputs[0], dtype=np.float32)


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate companion manifest.json against kurva_core.fields.schema."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Manifest must be a JSON object mapping.")

    schema_ver = manifest.get("schema_version", manifest.get("feature_schema_version"))
    if schema_ver is not None and schema_ver != FEATURE_SCHEMA_VERSION:
        raise ValueError(f"Manifest schema {schema_ver!r} != {FEATURE_SCHEMA_VERSION!r}.")

    num_channels = manifest.get("num_channels", manifest.get("out_channels"))
    if num_channels is not None and int(num_channels) != FIELD_NUM_CHANNELS:
        raise ValueError(f"Channels {num_channels} != FIELD_NUM_CHANNELS={FIELD_NUM_CHANNELS}.")

    channel_names = manifest.get("channel_names", manifest.get("channels"))
    if isinstance(channel_names, int):
        if channel_names != FIELD_NUM_CHANNELS:
            raise ValueError(f"Manifest channels={channel_names} != {FIELD_NUM_CHANNELS}.")
    elif channel_names is not None:
        if not isinstance(channel_names, Sequence) or isinstance(channel_names, (str, bytes)):
            raise ValueError("Manifest channel_names must be a sequence of strings.")
        if len(channel_names) != FIELD_NUM_CHANNELS:
            raise ValueError(f"channel_names len {len(channel_names)} != {FIELD_NUM_CHANNELS}.")
        if tuple(channel_names) != CHANNEL_NAMES:
            raise ValueError(
                f"Manifest channel_names do not match expected order {CHANNEL_NAMES!r}."
            )
    elif num_channels is None:
        if "feature_schema_version" not in manifest or "backbone_fp32_filename" not in manifest:
            raise ValueError(f"Manifest must specify channels={FIELD_NUM_CHANNELS}.")

    input_rank = manifest.get("input_rank")
    if input_rank is not None and int(input_rank) != 4:
        raise ValueError(f"Expected manifest input_rank=4 (N, 3, H, W), got {input_rank}.")

    output_rank = manifest.get("output_rank")
    if output_rank is not None and int(output_rank) != 4:
        raise ValueError(f"Expected manifest output_rank=4 (N, 11, H, W), got {output_rank}.")

    input_shape = manifest.get("input_shape")
    if input_shape is not None:
        if len(input_shape) != 4 or (input_shape[1] is not None and int(input_shape[1]) != 3):
            raise ValueError(
                f"Expected manifest input_shape rank 4 with 3 channels, got {input_shape}."
            )

    output_shape = manifest.get("output_shape")
    if output_shape is not None:
        if len(output_shape) != 4 or (
            output_shape[1] is not None and int(output_shape[1]) != FIELD_NUM_CHANNELS
        ):
            raise ValueError(
                f"Expected manifest output_shape rank 4 with {FIELD_NUM_CHANNELS} channels, "
                f"got {output_shape}."
            )


def _create_ort_session(
    model_path: Path,
    providers: Sequence[str] | None,
    intra_op_num_threads: int,
    inter_op_num_threads: int,
) -> OnnxRunner:
    """Create a deterministic CPU-configured onnxruntime.InferenceSession."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required when no custom runner/session is injected."
        ) from exc

    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max(1, int(intra_op_num_threads))
    sess_options.inter_op_num_threads = max(1, int(inter_op_num_threads))
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    provider_list = list(providers) if providers is not None else ["CPUExecutionProvider"]
    session = ort.InferenceSession(
        str(model_path), sess_options=sess_options, providers=provider_list
    )
    return _OrtSessionAdapter(session)


def normalize_input_batch(patches: np.ndarray) -> np.ndarray:
    """Normalize RGB/RGBA/grayscale patch or batch into float32 (N, 3, H, W)."""
    arr = np.asarray(patches)
    if arr.ndim == 2:
        arr = np.repeat(arr[None, ..., None], 3, axis=-1)
    elif arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            arr = arr[None, ...]
        elif arr.shape[0] in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))[None, ...]
        else:
            arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D image/batch tensor, got shape {arr.shape}.")

    if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        nchw = arr
    elif arr.shape[-1] in (1, 3, 4):
        nchw = np.transpose(arr, (0, 3, 1, 2))
    else:
        raise ValueError(f"Cannot infer channel axis for input shape {arr.shape}.")

    c = nchw.shape[1]
    if c == 1:
        nchw = np.repeat(nchw, 3, axis=1)
    elif c == 4:
        nchw = nchw[:, :3, :, :]

    if np.issubdtype(nchw.dtype, np.integer):
        out = nchw.astype(np.float32) / np.float32(255.0)
    else:
        out = nchw.astype(np.float32, copy=False)

    if not np.isfinite(out).all():
        raise ValueError("Input tensor contains NaN or Inf values.")
    return np.ascontiguousarray(out, dtype=np.float32)


class OnnxHybridProvider:
    """Hybrid ONNX perception field provider with schema validation and mock support."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        *,
        manifest: Mapping[str, Any] | None = None,
        runner: OnnxRunner | None = None,
        providers: Sequence[str] | None = None,
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
    ) -> None:
        rel = Path("models/kurva_v3/backbone_fp32.onnx")
        pkg = Path(__file__).resolve().parents[2] / rel
        auto = rel if rel.exists() else (pkg if pkg.exists() else Path("backbone_fp32.onnx"))
        self.model_path = Path(model_path) if model_path is not None else auto
        default_man = self.model_path.with_name("manifest.json")
        self.manifest_path = Path(manifest_path) if manifest_path is not None else default_man
        if manifest is not None:
            resolved_manifest = manifest
        else:
            if not self.manifest_path.exists():
                raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")
            resolved_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        validate_manifest(resolved_manifest)
        self.manifest: dict[str, Any] = dict(resolved_manifest)

        if runner is not None:
            self._runner: OnnxRunner = runner
        else:
            self._runner = _create_ort_session(
                self.model_path,
                providers=providers,
                intra_op_num_threads=intra_op_num_threads,
                inter_op_num_threads=inter_op_num_threads,
            )

    def predict_batch(self, patches: np.ndarray) -> np.ndarray:
        """Run batched inference and return validated (N, 11, H, W) float32 predictions."""
        inputs = normalize_input_batch(patches)
        n, _, h, w = inputs.shape
        raw_out = self._runner(inputs)
        out = np.asarray(raw_out, dtype=np.float32)
        expected_shape = (n, FIELD_NUM_CHANNELS, h, w)
        if out.shape != expected_shape:
            raise ValueError(
                f"Model output shape {out.shape} does not match expected {expected_shape}."
            )
        if not np.isfinite(out).all():
            raise ValueError("Model output contains NaN or Inf values.")
        return np.ascontiguousarray(out, dtype=np.float32)

    def compute(
        self,
        image_srgb: np.ndarray,
        linear_rgb: np.ndarray,
        oklab: np.ndarray,
        blend_gamma: float,
        noise_sigma: float,
        edge_blur: float,
    ) -> np.ndarray:
        """PerceptionFieldProvider-compatible single-image (H, W, 11) float16 output."""
        del linear_rgb, oklab, blend_gamma, noise_sigma, edge_blur
        batch_out = self.predict_batch(image_srgb)
        hwc = np.transpose(batch_out[0], (1, 2, 0)).astype(FIELD_DTYPE)
        spec = FieldTensorSpec(height=hwc.shape[0], width=hwc.shape[1])
        spec.validate(hwc)
        return hwc
