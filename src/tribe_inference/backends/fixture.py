"""A deterministic, anatomically indexed visualization fixture.

Lets the renderer be built and tested without real inference. It is a distinct
backend rather than a flavour of ``synthetic`` so nothing downstream can
mistake it for either real backend: ``validate_official_manifest`` rejects it,
and the UI shows its own banner.

Values are a closed-form function of vertex index and time, so output is
byte-identical across runs and left/right activation can be separated on
demand - which is how the renderer's index-order contract gets tested offline.
"""

from __future__ import annotations

import math

import numpy as np

from ..mesh import TOTAL_VERTICES, VERTICES_PER_HEMISPHERE
from ..schemas import InferenceRequest, ModelProvenance
from .base import BackendResult, ProgressFn

DEFAULT_TIMESTEPS = 40


def build_fixture(
    timesteps: int = DEFAULT_TIMESTEPS,
    *,
    left_only: bool = False,
) -> np.ndarray:
    """Two focal blobs with different temporal phases, one per hemisphere.

    ``left_only`` zeroes the right hemisphere, which gives the renderer a
    positive test that index 0..10241 lights only the left mesh.
    """
    index = np.arange(TOTAL_VERTICES, dtype=np.float32)
    left_seed, right_seed = 2500.0, VERTICES_PER_HEMISPHERE + 7300.0
    width = 900.0

    left_blob = np.exp(-(((index - left_seed) / width) ** 2), dtype=np.float32)
    right_blob = np.exp(-(((index - right_seed) / width) ** 2), dtype=np.float32)
    left_blob[VERTICES_PER_HEMISPHERE:] = 0.0
    right_blob[:VERTICES_PER_HEMISPHERE] = 0.0
    if left_only:
        right_blob[:] = 0.0

    out = np.empty((timesteps, TOTAL_VERTICES), dtype=np.float32)
    for step in range(timesteps):
        phase = 2.0 * math.pi * step / max(timesteps, 1)
        out[step] = left_blob * math.sin(phase) + right_blob * math.sin(phase + math.pi / 2.0)
    return out


class FixtureBackend:
    name = "visualization_fixture"

    def run(self, request: InferenceRequest, run_dir: str, progress: ProgressFn) -> BackendResult:
        timesteps = int(request.options.get("timesteps", DEFAULT_TIMESTEPS))
        left_only = bool(request.options.get("left_only", False))

        progress("predicting", 0.5, "Generating the visualization fixture")
        array = build_fixture(timesteps, left_only=left_only)

        provenance = ModelProvenance(
            id="visualization_fixture",
            revision=None,
            checkpoint_sha256=None,
            config_sha256=None,
            license="MIT",
            license_url="",
            attribution="Generated in this repository. No model was run.",
            training_provenance="No model. Values are a closed-form function of index and time.",
        )
        return BackendResult(
            predictions=array,
            model=provenance,
            data_source="visualization_fixture",
            # Ordering is true by construction here: this module writes the
            # hemispheres itself.
            hemisphere_order_verified=True,
            warnings=(
                "Rendering fixture. Not a prediction, not a model output, and not neuroscience.",
            ),
        )
