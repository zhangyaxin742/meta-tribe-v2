"""The four contracts crossing the inference boundary.

Frozen dataclasses with explicit ``to_dict``/``from_dict``/``validate`` rather
than pydantic, which would be a new dependency in a package that otherwise
needs only the standard library and NumPy.

The discriminators matter. A synthetic summary and an official manifest carry
different ``schema`` strings, and a synthetic summary has no ``prediction``
block at all - not a null one. ``validate_official_manifest`` rejects on the
discriminator before it inspects a single field, so the synthetic pipeline
cannot accidentally satisfy the official contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .errors import SchemaMismatch, SchemaValidationError
from .mesh import (
    HEMISPHERES,
    HRF_OFFSET_SECONDS,
    INDEX_ORDER,
    MESH_ID,
    TIMEBASE_HZ,
    TOTAL_VERTICES,
    VERTICES_PER_HEMISPHERE,
)

SCHEMA_REQUEST = "tribe_inference.request/1"
SCHEMA_READINESS = "tribe_inference.readiness/1"
SCHEMA_PROGRESS = "tribe_inference.progress/1"
SCHEMA_MANIFEST = "tribe_inference.completed_manifest/1"

#: The synthetic pipeline's own summary. Deliberately a different namespace.
SCHEMA_SYNTHETIC_SUMMARY = "brainencoder.synthetic_summary/1"

BackendName = Literal["synthetic", "official", "visualization_fixture"]
BACKENDS: tuple[str, ...] = ("synthetic", "official", "visualization_fixture")

#: Only the official checkpoint is bound by Meta's non-commercial licence.
OFFICIAL_LICENSE = "CC-BY-NC-4.0"
OFFICIAL_MODEL_ID = "facebook/tribev2"

MEDIA_TYPES: tuple[str, ...] = ("text", "audio", "video")

STAGES: tuple[str, ...] = (
    "queued",
    "claimed",
    "preparing_events",
    "extracting_features",
    "loading_checkpoint",
    "predicting",
    "serializing",
    "validating",
    "completed",
    "failed",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaValidationError(message)


def _require_str(payload: dict, key: str, context: str) -> str:
    value = payload.get(key)
    _require(isinstance(value, str) and bool(value), f"{context}.{key} must be a non-empty string")
    return value  # type: ignore[return-value]


def _require_sha256(payload: dict, key: str, context: str) -> str:
    value = _require_str(payload, key, context)
    _require(
        len(value) == 64 and all(character in "0123456789abcdef" for character in value),
        f"{context}.{key} must be a lowercase sha256 hex digest",
    )
    return value


# --------------------------------------------------------------------------
# 1. Inference request
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StimulusRef:
    path: str
    sha256: str
    media_type: str
    size_bytes: int
    duration_seconds: float | None = None

    def validate(self) -> None:
        _require(bool(self.path), "stimulus.path is required")
        _require(self.media_type in MEDIA_TYPES, f"stimulus.media_type must be one of {MEDIA_TYPES}")
        _require(self.size_bytes > 0, "stimulus.size_bytes must be positive")
        _require(len(self.sha256) == 64, "stimulus.sha256 must be a sha256 hex digest")
        if self.duration_seconds is not None:
            _require(self.duration_seconds > 0, "stimulus.duration_seconds must be positive")


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    run_id: str
    backend: str
    stimulus: StimulusRef
    created_at: str
    options: dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA_REQUEST

    def validate(self) -> None:
        _require(self.schema == SCHEMA_REQUEST, "request schema discriminator mismatch")
        _require(bool(self.request_id), "request_id is required")
        _require(bool(self.run_id), "run_id is required")
        _require(self.backend in BACKENDS, f"backend must be one of {BACKENDS}")
        _require(bool(self.created_at), "created_at is required")
        self.stimulus.validate()
        if self.backend == "official":
            # Official inference loads a pretrained checkpoint. There is no
            # training here, so training controls must not be smuggled in.
            forbidden = {"epochs", "hidden_dim", "output_dim", "learning_rate"}
            present = forbidden & set(self.options)
            _require(not present, f"official inference does not accept {sorted(present)}")
            _require(
                self.options.get("license_acknowledged") is True,
                "official inference requires license_acknowledged",
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "InferenceRequest":
        schema = payload.get("schema")
        if schema != SCHEMA_REQUEST:
            raise SchemaMismatch(f"expected {SCHEMA_REQUEST}, got {schema!r}")
        stimulus = payload.get("stimulus")
        _require(isinstance(stimulus, dict), "stimulus must be an object")
        request = cls(
            request_id=_require_str(payload, "request_id", "request"),
            run_id=_require_str(payload, "run_id", "request"),
            backend=_require_str(payload, "backend", "request"),
            stimulus=StimulusRef(
                path=_require_str(stimulus, "path", "stimulus"),
                sha256=_require_sha256(stimulus, "sha256", "stimulus"),
                media_type=_require_str(stimulus, "media_type", "stimulus"),
                size_bytes=int(stimulus.get("size_bytes", 0)),
                duration_seconds=stimulus.get("duration_seconds"),
            ),
            created_at=_require_str(payload, "created_at", "request"),
            options=dict(payload.get("options") or {}),
        )
        request.validate()
        return request


# --------------------------------------------------------------------------
# 2. Readiness
# --------------------------------------------------------------------------

CheckStatus = Literal["ok", "missing", "unsupported", "denied", "unknown"]

READINESS_CHECKS: tuple[str, ...] = (
    "python_version",
    "package_import",
    "torch_import",
    "cuda_device",
    "model_access",
    "encoder_assets",
    "cache_writable",
    "license_acknowledged",
    "media_support",
)


@dataclass(frozen=True)
class ReadinessCheck:
    name: str
    status: str
    detail: str = ""
    remediation: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True)
class ReadinessResult:
    backend: str
    checked_at: str
    checks: tuple[ReadinessCheck, ...]
    schema: str = SCHEMA_READINESS

    @property
    def ready(self) -> bool:
        return all(check.ok for check in self.checks)

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "backend": self.backend,
            "checked_at": self.checked_at,
            "ready": self.ready,
            "checks": [asdict(check) for check in self.checks],
        }


# --------------------------------------------------------------------------
# 3. Progress
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProgressEvent:
    run_id: str
    sequence: int
    emitted_at: str
    stage: str
    fraction: float = 0.0
    message: str = ""
    error: dict | None = None
    schema: str = SCHEMA_PROGRESS

    def validate(self) -> None:
        _require(self.stage in STAGES, f"stage must be one of {STAGES}")
        _require(self.sequence >= 0, "sequence must be non-negative")
        _require(0.0 <= self.fraction <= 1.0, "fraction must be within 0..1")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# 4. Completed manifest
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactRef:
    path: str
    sha256: str
    size_bytes: int
    format: str


@dataclass(frozen=True)
class ModelProvenance:
    id: str
    revision: str | None
    checkpoint_sha256: str | None
    config_sha256: str | None
    license: str
    license_url: str
    attribution: str
    training_provenance: str


@dataclass(frozen=True)
class PredictionSpec:
    mesh_id: str
    mesh_manifest_sha256: str | None
    hemispheres: tuple[str, ...]
    vertices_per_hemisphere: int
    total_vertices: int
    index_order: str
    timebase_hz: float
    hrf_offset_seconds: float
    timesteps: int
    dtype: str
    byte_order: str
    scientific: ArtifactRef
    browser: ArtifactRef


@dataclass(frozen=True)
class ValidationReport:
    finite: bool
    nonconstant: bool
    byte_size_matches: bool
    hemisphere_order_verified: bool
    verified_at: str


@dataclass(frozen=True)
class CompletedManifest:
    run_id: str
    backend: str
    data_source: str
    completed_at: str
    model: ModelProvenance
    stimulus: StimulusRef
    prediction: PredictionSpec
    validation: ValidationReport
    validated_on_real_fmri: bool = False
    warnings: tuple[str, ...] = ()
    schema: str = SCHEMA_MANIFEST

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["prediction"]["hemispheres"] = list(self.prediction.hemispheres)
        payload["warnings"] = list(self.warnings)
        return payload


def validate_official_manifest(payload: dict) -> dict:
    """Validates a completed manifest for a real-checkpoint run.

    Rejects on the schema discriminator first, so a synthetic summary can never
    reach the field checks - the two are structurally different documents, not
    the same document with fields missing.
    """
    if not isinstance(payload, dict):
        raise SchemaMismatch("manifest must be an object")

    schema = payload.get("schema")
    if schema != SCHEMA_MANIFEST:
        raise SchemaMismatch(f"expected {SCHEMA_MANIFEST}, got {schema!r}")

    backend = _require_str(payload, "backend", "manifest")
    _require(backend in BACKENDS, f"backend must be one of {BACKENDS}")
    _require_str(payload, "run_id", "manifest")
    _require_str(payload, "completed_at", "manifest")
    _require(payload.get("validated_on_real_fmri") is False,
             "validated_on_real_fmri must be false: this is a predicted response")

    prediction = payload.get("prediction")
    _require(isinstance(prediction, dict), "manifest.prediction is required")
    assert isinstance(prediction, dict)

    _require(prediction.get("mesh_id") == MESH_ID, f"prediction.mesh_id must be {MESH_ID}")
    _require(list(prediction.get("hemispheres") or []) == list(HEMISPHERES),
             f"prediction.hemispheres must be {list(HEMISPHERES)}")
    _require(prediction.get("index_order") == INDEX_ORDER,
             f"prediction.index_order must be {INDEX_ORDER}")
    _require(prediction.get("vertices_per_hemisphere") == VERTICES_PER_HEMISPHERE,
             f"prediction.vertices_per_hemisphere must be {VERTICES_PER_HEMISPHERE}")
    _require(prediction.get("total_vertices") == TOTAL_VERTICES,
             f"prediction.total_vertices must be {TOTAL_VERTICES}")
    _require(prediction.get("timebase_hz") == TIMEBASE_HZ,
             f"prediction.timebase_hz must be {TIMEBASE_HZ}")
    _require(prediction.get("hrf_offset_seconds") == HRF_OFFSET_SECONDS,
             f"prediction.hrf_offset_seconds must be {HRF_OFFSET_SECONDS}")
    _require(prediction.get("dtype") == "float32", "prediction.dtype must be float32")
    _require(prediction.get("byte_order") == "little", "prediction.byte_order must be little")

    timesteps = prediction.get("timesteps")
    _require(isinstance(timesteps, int) and timesteps > 0, "prediction.timesteps must be positive")
    assert isinstance(timesteps, int)

    # Cross-field: the counts must agree with each other, not merely exist.
    _require(
        prediction["vertices_per_hemisphere"] * len(HEMISPHERES) == prediction["total_vertices"],
        "per-hemisphere counts must sum to total_vertices",
    )

    for key in ("scientific", "browser"):
        artifact = prediction.get(key)
        _require(isinstance(artifact, dict), f"prediction.{key} is required")
        assert isinstance(artifact, dict)
        _require_str(artifact, "path", f"prediction.{key}")
        _require_sha256(artifact, "sha256", f"prediction.{key}")
        _require(int(artifact.get("size_bytes", 0)) > 0,
                 f"prediction.{key}.size_bytes must be positive")

    expected_bytes = timesteps * TOTAL_VERTICES * 4
    _require(
        int(prediction["browser"]["size_bytes"]) == expected_bytes,
        f"browser artifact must be {expected_bytes} bytes for {timesteps} timesteps",
    )

    stimulus = payload.get("stimulus")
    _require(isinstance(stimulus, dict), "manifest.stimulus is required")
    assert isinstance(stimulus, dict)
    _require_sha256(stimulus, "sha256", "stimulus")
    _require(stimulus.get("media_type") in MEDIA_TYPES, "stimulus.media_type is invalid")

    model = payload.get("model")
    _require(isinstance(model, dict), "manifest.model is required")
    assert isinstance(model, dict)
    _require_str(model, "id", "model")
    _require_str(model, "license", "model")
    _require_str(model, "attribution", "model")
    _require_str(model, "training_provenance", "model")

    validation = payload.get("validation")
    _require(isinstance(validation, dict), "manifest.validation is required")
    assert isinstance(validation, dict)
    for flag in ("finite", "nonconstant", "byte_size_matches", "hemisphere_order_verified"):
        _require(validation.get(flag) is True, f"validation.{flag} must be true to publish")

    if backend == "official":
        _require(payload.get("data_source") == "official_checkpoint",
                 "an official run must record data_source official_checkpoint")
        _require(model.get("license") == OFFICIAL_LICENSE,
                 f"an official run must record the {OFFICIAL_LICENSE} licence")
        _require(model.get("id") == OFFICIAL_MODEL_ID,
                 f"an official run must record model id {OFFICIAL_MODEL_ID}")
        _require_sha256(model, "checkpoint_sha256", "model")
        _require_sha256(model, "config_sha256", "model")

    return payload
