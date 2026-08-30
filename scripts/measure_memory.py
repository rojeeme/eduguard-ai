"""Measure resident memory while loading and exercising both model bundles."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.schemas import Stage  # noqa: E402
from app.services.predictor import ModelUnavailableError, PredictorService  # noqa: E402


def rss_bytes() -> int:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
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

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(MemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.WorkingSetSize)

    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-mb", type=float, default=512.0)
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()

    predictor = PredictorService(get_settings())
    before = rss_bytes()
    predictor.load_all()
    after_load = rss_bytes()
    unavailable = []
    for stage in Stage:
        try:
            model = predictor.require(stage)
        except ModelUnavailableError:
            unavailable.append(stage.value)
            continue
        sample = {
            feature: model.reference_values.get(feature, 0)
            for feature in model.features
        }
        for _ in range(args.iterations):
            predictor.predict_probabilities(stage, sample)
    after_predictions = rss_bytes()
    peak = max(before, after_load, after_predictions)
    result = {
        "limit_mb": args.limit_mb,
        "rss_before_mb": round(before / 1024**2, 2),
        "rss_after_load_mb": round(after_load / 1024**2, 2),
        "rss_after_predictions_mb": round(after_predictions / 1024**2, 2),
        "within_limit": peak <= args.limit_mb * 1024**2,
        "models_unavailable": unavailable,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["within_limit"] and not unavailable else 1


if __name__ == "__main__":
    raise SystemExit(main())
