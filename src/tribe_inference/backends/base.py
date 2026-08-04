"""The backend contract the worker drives."""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from ..schemas import InferenceRequest, ModelProvenance

#: Called with (stage, fraction, message).
ProgressFn = Callable[[str, float, str], None]


class BackendResult:
    """A prediction plus the provenance needed to publish it."""

    def __init__(
        self,
        predictions: np.ndarray,
        model: ModelProvenance,
        *,
        data_source: str,
        hemisphere_order_verified: bool,
        warnings: tuple[str, ...] = (),
    ) -> None:
        self.predictions = predictions
        self.model = model
        self.data_source = data_source
        # The worker refuses to publish when this is False. Vertex count alone
        # is not evidence of left-then-right ordering.
        self.hemisphere_order_verified = hemisphere_order_verified
        self.warnings = warnings


class Backend(Protocol):
    name: str

    def run(self, request: InferenceRequest, run_dir: str, progress: ProgressFn) -> BackendResult:
        ...
