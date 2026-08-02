"""Prediction serialization and the scientific output contract.

Two artifacts per run:

* ``predictions.npz`` - compressed NumPy, for download and reuse;
* ``predictions.f32`` - raw little-endian float32, for the browser, which
  fetches individual timesteps by byte range.

Time-by-vertex arrays are never serialized as JSON: one minute of predictions
is roughly 1.23 million values.
"""

from __future__ import annotations

import os

import numpy as np

from .errors import PredictionInvalid
from .hashing import sha256_file
from .mesh import TOTAL_VERTICES
from .schemas import ArtifactRef

BYTES_PER_VALUE = 4
BROWSER_DTYPE = "<f4"


def validate_prediction_array(array: np.ndarray) -> None:
    """Enforces the contract before anything is written.

    A prediction that is the wrong shape, non-finite, or completely flat is a
    failure, not a result. Publishing one would look like a successful run and
    render as a plausible but meaningless brain map.
    """
    if not isinstance(array, np.ndarray):
        raise PredictionInvalid("prediction must be a numpy array")
    if array.ndim != 2:
        raise PredictionInvalid(f"prediction must be 2-D, got {array.ndim} dimensions")
    if array.shape[1] != TOTAL_VERTICES:
        raise PredictionInvalid(
            f"prediction must have {TOTAL_VERTICES} vertices, got {array.shape[1]}"
        )
    if array.shape[0] < 1:
        raise PredictionInvalid("prediction must have at least one timestep")
    if not np.isfinite(array).all():
        raise PredictionInvalid("prediction contains NaN or infinite values")
    if float(np.nanstd(array)) <= 0.0:
        raise PredictionInvalid("prediction is constant across every vertex and timestep")


def expected_browser_bytes(timesteps: int) -> int:
    return timesteps * TOTAL_VERTICES * BYTES_PER_VALUE


def timestep_byte_range(timestep: int, timesteps: int) -> tuple[int, int]:
    """Inclusive byte range of one timestep in the .f32 artifact.

    The TypeScript reader must produce identical offsets; a shared fixture
    asserts that.
    """
    if not 0 <= timestep < timesteps:
        raise IndexError(f"timestep {timestep} is outside 0..{timesteps - 1}")
    stride = TOTAL_VERTICES * BYTES_PER_VALUE
    start = timestep * stride
    return start, start + stride - 1


def write_scientific_predictions(path: str | os.PathLike[str], array: np.ndarray, **extra) -> ArtifactRef:
    """Writes the compressed NumPy artifact."""
    validate_prediction_array(array)
    np.savez_compressed(path, predictions=array.astype(np.float32, copy=False), **extra)
    # np.savez_compressed appends .npz when the name lacks it.
    written = str(path)
    if not os.path.exists(written) and os.path.exists(written + ".npz"):
        written = written + ".npz"
    return ArtifactRef(
        path=os.path.basename(written),
        sha256=sha256_file(written),
        size_bytes=os.path.getsize(written),
        format="npz",
    )


def write_browser_predictions(path: str | os.PathLike[str], array: np.ndarray) -> ArtifactRef:
    """Writes the raw little-endian float32 artifact the renderer reads."""
    validate_prediction_array(array)
    contiguous = np.ascontiguousarray(array, dtype=BROWSER_DTYPE)
    contiguous.tofile(os.fspath(path))

    size = os.path.getsize(path)
    expected = expected_browser_bytes(array.shape[0])
    if size != expected:
        raise PredictionInvalid(f"browser artifact is {size} bytes, expected {expected}")

    return ArtifactRef(
        path=os.path.basename(os.fspath(path)),
        sha256=sha256_file(path),
        size_bytes=size,
        format="f32",
    )


def read_browser_timestep(path: str | os.PathLike[str], timestep: int) -> np.ndarray:
    """Reads one timestep back out of the .f32 artifact."""
    size = os.path.getsize(path)
    stride = TOTAL_VERTICES * BYTES_PER_VALUE
    if size % stride != 0:
        raise PredictionInvalid(
            f"artifact is {size} bytes, which is not a whole number of timesteps"
        )
    timesteps = size // stride
    start, _ = timestep_byte_range(timestep, timesteps)

    with open(path, "rb") as handle:
        handle.seek(start)
        payload = handle.read(stride)
    if len(payload) != stride:
        raise PredictionInvalid("artifact is truncated")
    return np.frombuffer(payload, dtype=BROWSER_DTYPE)
