"""Real-weight ONNX smoke test and latency benchmark for Phase 4 inference."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from kurva_core.inference import (
    AnytimeBudgetGovernor,
    DualResolutionSparseTiler,
    OklabResidualRefiner,
    OnnxHybridProvider,
)

MODEL_PATH = Path("models/kurva_v3/backbone_fp32.onnx")
MANIFEST_PATH = Path("models/kurva_v3/manifest.json")


def _peak_rss_mb() -> float:
    """Return process peak RSS in megabytes without external dependencies."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(proc, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        return 0.0

    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _make_synthetic_geometric_image(size: int = 512) -> np.ndarray:
    """Create a 512x512 synthetic sRGB geometric image with flat and high-contrast regions."""
    img = np.full((size, size, 3), 0.08, dtype=np.float32)
    img[96:240, 96:280, :] = np.array([0.92, 0.25, 0.18], dtype=np.float32)
    yy, xx = np.ogrid[:size, :size]
    circle = (xx - 352) ** 2 + (yy - 340) ** 2 <= 72**2
    img[circle] = np.array([0.15, 0.78, 0.88], dtype=np.float32)
    return img


def _reconstruct_from_field(field: np.ndarray) -> np.ndarray:
    """Deterministic field-to-sRGB projection for smoke-test Oklab residual tracking."""
    rgb = 0.5 + 0.25 * np.tanh(np.transpose(field[:3], (1, 2, 0)))
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Real ONNX weights not present")
def test_real_onnx_phase4_smoke_and_latency() -> None:
    """Run full Phase 4 pipeline on real kurva_v3 ONNX weights and report metrics."""
    assert MANIFEST_PATH.exists(), f"Missing manifest at {MANIFEST_PATH}"

    provider = OnnxHybridProvider()
    assert provider.model_path == MODEL_PATH
    assert provider.manifest_path == MANIFEST_PATH

    image = _make_synthetic_geometric_image(512)
    governor = AnytimeBudgetGovernor(budget_ms=15000.0)
    tiler = DualResolutionSparseTiler(provider, tile_size=256, overlap=32)
    refiner = OklabResidualRefiner(provider, tile_size=256, overlap=32, max_refinement_iters=2)

    t0 = time.perf_counter()
    tiling_res = tiler.run(image, budget_governor=governor)
    init_recon = _reconstruct_from_field(tiling_res.field)
    refined = refiner.refine(
        image,
        tiling_res.field,
        init_recon,
        _reconstruct_from_field,
        budget_governor=governor,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_rss_mb = _peak_rss_mb()

    pred_batch = refined.field[None, ...]
    assert pred_batch.shape == (1, 11, 512, 512)
    assert pred_batch.dtype == np.float32
    assert np.isfinite(pred_batch).all()

    assert len(refined.mean_delta_e_history) >= 1
    assert all(np.isfinite(val) for val in refined.mean_delta_e_history)
    for prev_de, next_de in zip(refined.mean_delta_e_history, refined.mean_delta_e_history[1:]):
        assert next_de <= prev_de + 0.05

    print(
        f"\n[real-onnx-smoke] latency_ms={elapsed_ms:.2f} "
        f"active_tiles={tiling_res.active_tiles} skipped_tiles={tiling_res.skipped_tiles} "
        f"total_tiles={tiling_res.total_tiles} peak_rss_mb={peak_rss_mb:.2f} "
        f"delta_e_history={[round(v, 5) for v in refined.mean_delta_e_history]}"
    )
