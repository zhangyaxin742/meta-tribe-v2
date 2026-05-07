from __future__ import annotations

import numpy as np


def mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    value = np.mean((predictions - targets) ** 2)
    return float(value)


def pearson(predictions: np.ndarray, targets: np.ndarray) -> float:
    x = predictions.reshape(-1).astype(np.float64)
    y = targets.reshape(-1).astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if denom == 0:
        return 0.0
    return float(np.sum(x * y) / denom)


def ensure_finite(name: str, value: float) -> None:
    if not np.isfinite(value):
        raise FloatingPointError(f"{name} became non-finite.")
