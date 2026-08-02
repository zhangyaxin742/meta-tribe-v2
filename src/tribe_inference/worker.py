"""The inference worker.

Publishing is atomic: every artifact is written into ``<run_dir>/.staging``,
moved into place one at a time, and ``manifest.json`` is replaced last. The
manifest's presence is the commit signal, and it carries a sha256 per artifact
so a torn intermediate state is detectable rather than silently served.
"""

from __future__ import annotations

import datetime as _datetime
import json
import os
import shutil
import time

from .backends import get_backend
from .errors import InferenceError, OrderingUnverified
from .hashing import sha256_file
from .mesh import (
    HEMISPHERES,
    HRF_OFFSET_SECONDS,
    INDEX_ORDER,
    MESH_ID,
    TIMEBASE_HZ,
    TOTAL_VERTICES,
    VERTICES_PER_HEMISPHERE,
)
from .queue import JobQueue, QueueEntry
from .schemas import (
    CompletedManifest,
    InferenceRequest,
    PredictionSpec,
    ProgressEvent,
    ValidationReport,
    validate_official_manifest,
)
from .serialization import (
    expected_browser_bytes,
    validate_prediction_array,
    write_browser_predictions,
    write_scientific_predictions,
)

MANIFEST_NAME = "manifest.json"
PROGRESS_NAME = "progress.jsonl"
STAGING_DIR = ".staging"
SCIENTIFIC_NAME = "predictions.npz"
BROWSER_NAME = "predictions.f32"


def _now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


class ProgressLog:
    """Appends one JSON object per line, matching the existing metrics.jsonl shape."""

    def __init__(self, run_dir: str, run_id: str) -> None:
        self.path = os.path.join(run_dir, PROGRESS_NAME)
        self.run_id = run_id
        self.sequence = 0

    def emit(self, stage: str, fraction: float = 0.0, message: str = "", error: dict | None = None) -> None:
        event = ProgressEvent(
            run_id=self.run_id,
            sequence=self.sequence,
            emitted_at=_now(),
            stage=stage,
            fraction=max(0.0, min(1.0, fraction)),
            message=message,
            error=error,
        )
        event.validate()
        self.sequence += 1
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict()) + "\n")


def process_request(request: InferenceRequest, run_dir: str) -> dict:
    """Runs one request and publishes it atomically. Returns the manifest."""
    os.makedirs(run_dir, exist_ok=True)

    existing = os.path.join(run_dir, MANIFEST_NAME)
    if os.path.exists(existing):
        # Idempotent: a re-claimed run that already published is done.
        with open(existing, encoding="utf-8") as handle:
            return json.load(handle)

    progress = ProgressLog(run_dir, request.run_id)
    progress.emit("claimed", 0.0, "Claimed by a worker")

    staging = os.path.join(run_dir, STAGING_DIR)
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)

    try:
        backend = get_backend(request.backend)
        result = backend.run(request, run_dir, lambda stage, fraction, message: progress.emit(stage, fraction, message))

        if not result.hemisphere_order_verified:
            raise OrderingUnverified("the backend could not prove left-then-right ordering")

        progress.emit("validating", 0.8, "Checking the prediction contract")
        validate_prediction_array(result.predictions)
        timesteps = int(result.predictions.shape[0])

        progress.emit("serializing", 0.9, "Writing artifacts")
        scientific = write_scientific_predictions(
            os.path.join(staging, SCIENTIFIC_NAME), result.predictions
        )
        browser = write_browser_predictions(os.path.join(staging, BROWSER_NAME), result.predictions)

        manifest = CompletedManifest(
            run_id=request.run_id,
            backend=request.backend,
            data_source=result.data_source,
            completed_at=_now(),
            model=result.model,
            stimulus=request.stimulus,
            prediction=PredictionSpec(
                mesh_id=MESH_ID,
                mesh_manifest_sha256=_mesh_manifest_sha256(),
                hemispheres=HEMISPHERES,
                vertices_per_hemisphere=VERTICES_PER_HEMISPHERE,
                total_vertices=TOTAL_VERTICES,
                index_order=INDEX_ORDER,
                timebase_hz=TIMEBASE_HZ,
                hrf_offset_seconds=HRF_OFFSET_SECONDS,
                timesteps=timesteps,
                dtype="float32",
                byte_order="little",
                scientific=scientific,
                browser=browser,
            ),
            validation=ValidationReport(
                finite=True,
                nonconstant=True,
                byte_size_matches=browser.size_bytes == expected_browser_bytes(timesteps),
                hemisphere_order_verified=True,
                verified_at=_now(),
            ),
            warnings=result.warnings,
        )

        payload = manifest.to_dict()
        # Refuse to publish anything the reader would later reject.
        validate_official_manifest(payload)

        for name in (SCIENTIFIC_NAME, BROWSER_NAME):
            os.replace(os.path.join(staging, name), os.path.join(run_dir, name))
        # The manifest lands last: its presence is the commit.
        temporary_manifest = os.path.join(staging, MANIFEST_NAME)
        with open(temporary_manifest, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(temporary_manifest, os.path.join(run_dir, MANIFEST_NAME))

        progress.emit("completed", 1.0, "Published")
        return payload

    except InferenceError as error:
        progress.emit("failed", 1.0, "Run failed", error=error.to_dict())
        raise
    except Exception as error:  # noqa: BLE001
        wrapped = InferenceError(str(error))
        progress.emit("failed", 1.0, "Run failed", error=wrapped.to_dict())
        raise wrapped from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _mesh_manifest_sha256() -> str | None:
    """Binds a run to the exact geometry it will be rendered against."""
    path = os.path.join(os.getcwd(), "public", "mesh", MESH_ID, "manifest.json")
    return sha256_file(path) if os.path.exists(path) else None


def run_worker(
    queue_root: str,
    runs_root: str,
    worker_id: str,
    *,
    once: bool = False,
    idle_sleep: float = 0.5,
    max_iterations: int | None = None,
) -> int:
    """Claims and processes queued requests. Returns the number processed."""
    queue = JobQueue(queue_root)
    queue.heartbeat(worker_id)
    queue.recover_stale()

    processed = 0
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        iterations += 1
        queue.heartbeat(worker_id)

        entry: QueueEntry | None = queue.claim(worker_id)
        if entry is None:
            if once:
                break
            time.sleep(idle_sleep)
            continue

        run_dir = os.path.join(runs_root, entry.run_id)
        try:
            request = InferenceRequest.from_dict(entry.payload)
            process_request(request, run_dir)
            queue.complete(entry, worker_id)
        except InferenceError as error:
            queue.fail(entry, worker_id, error.to_dict())
        except Exception as error:  # noqa: BLE001
            queue.fail(entry, worker_id, InferenceError(str(error)).to_dict())
        processed += 1
        if once:
            break

    return processed
