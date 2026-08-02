"""The synthetic backend.

Delegates to the existing brainencoder pipeline. It deliberately cannot
produce a completed manifest: its output is 64 arbitrary channels with no
anatomical meaning, so there is nothing to map onto a cortical surface.

Kept as a fixture and a plumbing check, per the roadmap's clean-room note.
"""

from __future__ import annotations

from ..errors import BackendUnavailable
from ..schemas import InferenceRequest
from .base import BackendResult, ProgressFn


class SyntheticBackend:
    name = "synthetic"

    def run(self, request: InferenceRequest, run_dir: str, progress: ProgressFn) -> BackendResult:
        raise BackendUnavailable(
            "the synthetic pipeline does not produce cortical predictions",
            remediation=(
                "Run the synthetic path through brainencoder.cli, which writes its own "
                "explicitly synthetic summary. It has no fsaverage5 output to publish."
            ),
        )
