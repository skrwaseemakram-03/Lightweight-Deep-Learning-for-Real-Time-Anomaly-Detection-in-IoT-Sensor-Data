from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Callable

import numpy as np
import psutil


def file_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size if Path(path).exists() else 0


def hardware_environment() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
    }


def latency_profile(predict_fn: Callable[[np.ndarray], object], sample: np.ndarray, warmup: int = 20, runs: int = 200) -> dict[str, float]:
    for _ in range(warmup):
        predict_fn(sample)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        predict_fn(sample)
        timings.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(timings)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "std_ms": float(arr.std()),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_samples_per_second": float((len(sample) * 1000.0) / arr.mean()) if arr.mean() else 0.0,
    }
