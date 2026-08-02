"""Adapter around Meta's official TRIBE v2 implementation.

``tribev2`` is imported lazily, inside functions, and never at module scope.
The synthetic path must stay importable on a CPU-only host with NumPy and
nothing else.

This module is written but unvalidated: it has never been run against the real
checkpoint. See docs/runbooks/official-inference-environment.md.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from ..errors import (
    BackendUnavailable,
    ModelAccessDenied,
    OrderingUnverified,
    UnsupportedMedia,
    sanitize,
)
from ..hashing import sha256_file
from ..mesh import HEMISPHERES, INDEX_ORDER, TOTAL_VERTICES
from ..schemas import (
    OFFICIAL_LICENSE,
    OFFICIAL_MODEL_ID,
    InferenceRequest,
    ModelProvenance,
)
from .base import BackendResult, ProgressFn

LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
ATTRIBUTION = "TRIBE v2, Meta AI (facebook/tribev2), CC BY-NC 4.0"

SUPPORTED_MEDIA = {"text", "audio", "video"}


def _import_tribe() -> Any:
    try:
        import tribev2  # type: ignore
    except ImportError as error:
        raise BackendUnavailable(
            sanitize(str(error)),
            remediation="Install the official environment: envs/official/requirements.txt",
        ) from None
    return tribev2


def cache_folder() -> str:
    return os.environ.get("TRIBE_CACHE_DIR") or os.path.join(os.getcwd(), ".cache", "tribev2")


def verify_index_order(model_config: Any) -> bool:
    """Whether left-then-right ordering is *declared* by the loaded config.

    Returns False when the config does not state it. The worker treats that as
    a hard publish blocker rather than recording
    ``hemisphere_order_verified: false`` and shipping anyway - a mirrored brain
    map is indistinguishable from a correct one by eye.

    A matching vertex count is explicitly not sufficient evidence.
    """
    if model_config is None:
        return False

    declared = None
    for attribute in ("hemisphere_order", "index_order", "vertex_order"):
        declared = getattr(model_config, attribute, None)
        if declared is None and isinstance(model_config, dict):
            declared = model_config.get(attribute)
        if declared is not None:
            break

    if declared is None:
        return False
    if isinstance(declared, (list, tuple)):
        return [str(value).lower() for value in declared] == list(HEMISPHERES)
    return str(declared).lower().replace("-", "_") == INDEX_ORDER


def _checkpoint_paths(model: Any) -> tuple[str | None, str | None]:
    """Best-effort resolution of the on-disk config and checkpoint."""
    config_path = getattr(model, "config_path", None)
    checkpoint_path = getattr(model, "checkpoint_path", None)
    folder = getattr(model, "cache_folder", None) or cache_folder()
    if config_path is None:
        candidate = os.path.join(folder, "config.yaml")
        config_path = candidate if os.path.exists(candidate) else None
    if checkpoint_path is None:
        candidate = os.path.join(folder, "best.ckpt")
        checkpoint_path = candidate if os.path.exists(candidate) else None
    return config_path, checkpoint_path


class OfficialBackend:
    name = "official"

    def run(self, request: InferenceRequest, run_dir: str, progress: ProgressFn) -> BackendResult:
        if request.stimulus.media_type not in SUPPORTED_MEDIA:
            raise UnsupportedMedia(f"media type {request.stimulus.media_type} is not supported")
        if not os.path.exists(request.stimulus.path):
            raise UnsupportedMedia("the stimulus file is missing")

        tribev2 = _import_tribe()
        progress("loading_checkpoint", 0.1, "Loading the official checkpoint")

        try:
            model = tribev2.TribeModel.from_pretrained(
                OFFICIAL_MODEL_ID, cache_folder=cache_folder()
            )
        except Exception as error:  # noqa: BLE001 - mapped to a stable code
            message = sanitize(str(error))
            if any(word in message.lower() for word in ("401", "403", "gated", "unauthor", "access")):
                raise ModelAccessDenied(
                    message,
                    remediation="Accept the model licence on Hugging Face and set HF_TOKEN.",
                ) from None
            raise BackendUnavailable(message) from None

        config = getattr(model, "config", None)
        if not verify_index_order(config):
            raise OrderingUnverified(
                "the checkpoint config does not declare hemisphere ordering",
                remediation=(
                    "Confirm left-then-right ordering against the official implementation "
                    "and record the evidence before publishing."
                ),
            )

        progress("preparing_events", 0.3, "Preparing the events dataframe")
        media_kwarg = {
            "video": "video_path",
            "audio": "audio_path",
            "text": "text_path",
        }[request.stimulus.media_type]
        try:
            events = model.get_events_dataframe(**{media_kwarg: request.stimulus.path})
        except Exception as error:  # noqa: BLE001
            raise UnsupportedMedia(sanitize(str(error))) from None

        progress("predicting", 0.6, "Running inference")
        try:
            predictions, _segments = model.predict(events)
        except Exception as error:  # noqa: BLE001
            raise BackendUnavailable(sanitize(str(error))) from None

        array = np.asarray(predictions, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != TOTAL_VERTICES:
            raise BackendUnavailable(
                f"the checkpoint returned shape {array.shape}, expected [T, {TOTAL_VERTICES}]"
            )

        config_path, checkpoint_path = _checkpoint_paths(model)
        provenance = ModelProvenance(
            id=OFFICIAL_MODEL_ID,
            revision=getattr(model, "revision", None),
            checkpoint_sha256=sha256_file(checkpoint_path) if checkpoint_path else None,
            config_sha256=sha256_file(config_path) if config_path else None,
            license=OFFICIAL_LICENSE,
            license_url=LICENSE_URL,
            attribution=ATTRIBUTION,
            training_provenance="Pretrained by Meta AI on fMRI recordings; not trained here.",
        )

        return BackendResult(
            predictions=array,
            model=provenance,
            data_source="official_checkpoint",
            hemisphere_order_verified=True,
            warnings=(
                "Predicted average-subject response. Not a measurement, not a personal scan, "
                "and not a diagnosis.",
                f"Non-commercial use only under {OFFICIAL_LICENSE}.",
            ),
        )
