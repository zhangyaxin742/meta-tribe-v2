"""Stable error codes and sanitization for the inference boundary.

Failure detail from the official pipeline can carry cache paths, Hugging Face
tokens, and tracebacks. Everything that leaves this package goes through
``sanitize`` first.
"""

from __future__ import annotations

import os
import re

SENSITIVE_KEY = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL)", re.IGNORECASE)
MAX_DETAIL_LENGTH = 500

# Anything that looks like a bearer credential, even if it never went through
# an environment variable.
TOKEN_SHAPED = re.compile(r"\b(hf_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,})\b")


class InferenceError(Exception):
    """Base class. ``code`` is stable; ``detail`` is already sanitized."""

    code = "inference_failed"

    def __init__(self, detail: str = "", *, remediation: str = "") -> None:
        self.detail = sanitize(detail)
        self.remediation = remediation
        super().__init__(f"{self.code}: {self.detail}" if self.detail else self.code)

    def to_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail, "remediation": self.remediation}


class ConfigurationError(InferenceError):
    code = "configuration_invalid"


class SchemaMismatch(InferenceError):
    """A payload does not belong to the schema it was validated against."""

    code = "schema_mismatch"


class SchemaValidationError(InferenceError):
    code = "schema_invalid"


class BackendUnavailable(InferenceError):
    """The backend cannot run here: missing package, wrong Python, no device."""

    code = "backend_unavailable"


class ModelAccessDenied(InferenceError):
    code = "model_access_denied"


class UnsupportedMedia(InferenceError):
    code = "unsupported_media"


class PredictionInvalid(InferenceError):
    """Output failed the scientific contract: shape, finiteness, or variance."""

    code = "prediction_invalid"


class OrderingUnverified(InferenceError):
    """Hemisphere ordering could not be proven from the checkpoint config.

    A hard publish blocker. Vertex count alone is not sufficient evidence, and
    publishing an unproven ordering would render every value on the wrong side
    of the brain while looking entirely plausible.
    """

    code = "ordering_unverified"


class QueueError(InferenceError):
    code = "queue_failed"


class WorkerLost(InferenceError):
    code = "worker_lost"


def _secret_values() -> list[str]:
    values = []
    for key, value in os.environ.items():
        if value and len(value) >= 8 and SENSITIVE_KEY.search(key):
            values.append(value)
    return sorted(values, key=len, reverse=True)


def sanitize(text: str) -> str:
    """Strips host paths and credentials, and truncates."""
    if not text:
        return ""

    output = str(text)
    for secret in _secret_values():
        output = output.replace(secret, "<redacted>")
    output = TOKEN_SHAPED.sub("<redacted>", output)

    for original, placeholder in (
        (os.getcwd(), "<root>"),
        (os.path.expanduser("~"), "<home>"),
    ):
        if not original:
            continue
        for variant in {original, original.replace("\\", "/"), original.replace("/", "\\")}:
            output = output.replace(variant, placeholder)

    output = " ".join(output.split())
    if len(output) > MAX_DETAIL_LENGTH:
        output = output[:MAX_DETAIL_LENGTH] + "..."
    return output
