"""Readiness diagnostics.

Every failure mode of the official pipeline - wrong Python, torch/driver
mismatch, ungated model access, unwritable cache, unacknowledged licence - is
reported as a named check with a remediation string, rather than surfacing as
a stack trace from deep inside a model load.

Each check is isolated and cannot raise; detail is sanitized.
"""

from __future__ import annotations

import datetime as _datetime
import importlib
import os
import sys

from .errors import sanitize
from .schemas import ReadinessCheck, ReadinessResult

#: tribev2's dependency graph is not built for newer interpreters.
SUPPORTED_PYTHON = ((3, 11), (3, 12))


def _now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _check(name: str, fn) -> ReadinessCheck:
    try:
        return fn()
    except Exception as error:  # noqa: BLE001 - a check must never break the report
        return ReadinessCheck(name=name, status="unknown", detail=sanitize(str(error)))


def _python_version() -> ReadinessCheck:
    current = sys.version_info[:2]
    if current in SUPPORTED_PYTHON:
        return ReadinessCheck("python_version", "ok", detail=f"{current[0]}.{current[1]}")
    supported = ", ".join(f"{major}.{minor}" for major, minor in SUPPORTED_PYTHON)
    return ReadinessCheck(
        "python_version",
        "unsupported",
        detail=f"running {current[0]}.{current[1]}",
        remediation=f"Create the official environment on Python {supported}.",
    )


def _module(name: str, check_name: str, remediation: str) -> ReadinessCheck:
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        return ReadinessCheck(check_name, "missing", detail=sanitize(str(error)),
                              remediation=remediation)
    version = getattr(module, "__version__", "unknown")
    return ReadinessCheck(check_name, "ok", detail=f"{name} {version}")


def _cuda_device() -> ReadinessCheck:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return ReadinessCheck(
            "cuda_device",
            "missing",
            detail="torch is not installed",
            remediation="Install torch matched to the driver's CUDA version.",
        )
    if not torch.cuda.is_available():
        return ReadinessCheck(
            "cuda_device",
            "unsupported",
            detail="no CUDA device is visible",
            remediation="Check the NVIDIA driver and that torch was built for this CUDA version.",
        )
    return ReadinessCheck("cuda_device", "ok", detail=torch.cuda.get_device_name(0))


def _model_access() -> ReadinessCheck:
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        return ReadinessCheck(
            "model_access",
            "denied",
            detail="no Hugging Face token is set",
            remediation="Set HF_TOKEN and accept the gated model terms.",
        )
    return ReadinessCheck("model_access", "ok", detail="a token is present")


def _encoder_assets() -> ReadinessCheck:
    from .backends.official import cache_folder

    folder = cache_folder()
    if not os.path.isdir(folder):
        return ReadinessCheck(
            "encoder_assets",
            "missing",
            detail="the cache folder does not exist yet",
            remediation="The first run downloads tens of gigabytes; size the disk first.",
        )
    present = [name for name in ("config.yaml", "best.ckpt") if os.path.exists(os.path.join(folder, name))]
    if len(present) < 2:
        return ReadinessCheck(
            "encoder_assets", "missing", detail=f"cached: {present or 'nothing'}",
            remediation="Run the download step in the official environment runbook.",
        )
    return ReadinessCheck("encoder_assets", "ok", detail="config.yaml and best.ckpt are cached")


def _cache_writable() -> ReadinessCheck:
    from .backends.official import cache_folder

    folder = cache_folder()
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".write-probe")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.unlink(probe)
    except OSError as error:
        return ReadinessCheck("cache_writable", "denied", detail=sanitize(str(error)),
                              remediation="Point TRIBE_CACHE_DIR at a writable disk.")
    return ReadinessCheck("cache_writable", "ok", detail="the cache folder is writable")


def _license_acknowledged() -> ReadinessCheck:
    if os.environ.get("TRIBE_LICENSE_ACKNOWLEDGED") == "1":
        return ReadinessCheck("license_acknowledged", "ok", detail="CC BY-NC 4.0 acknowledged")
    return ReadinessCheck(
        "license_acknowledged",
        "denied",
        detail="the non-commercial licence has not been acknowledged",
        remediation="Set TRIBE_LICENSE_ACKNOWLEDGED=1 to confirm non-commercial use.",
    )


def _media_support() -> ReadinessCheck:
    import shutil

    if shutil.which("ffmpeg"):
        return ReadinessCheck("media_support", "ok", detail="ffmpeg is on PATH")
    return ReadinessCheck(
        "media_support",
        "missing",
        detail="ffmpeg was not found",
        remediation="Install ffmpeg; audio and video stimuli need it.",
    )


def check_readiness(backend: str) -> ReadinessResult:
    if backend in ("synthetic", "visualization_fixture"):
        # Both run offline on NumPy alone.
        checks = (ReadinessCheck("package_import", "ok", detail="numpy only"),)
        return ReadinessResult(backend=backend, checked_at=_now(), checks=checks)

    checks = (
        _check("python_version", _python_version),
        _check("package_import", lambda: _module(
            "tribev2", "package_import",
            "pip install -r envs/official/requirements.txt")),
        _check("torch_import", lambda: _module(
            "torch", "torch_import",
            "Install torch matched to the driver's CUDA version, before tribev2.")),
        _check("cuda_device", _cuda_device),
        _check("model_access", _model_access),
        _check("encoder_assets", _encoder_assets),
        _check("cache_writable", _cache_writable),
        _check("license_acknowledged", _license_acknowledged),
        _check("media_support", _media_support),
    )
    return ReadinessResult(backend=backend, checked_at=_now(), checks=checks)
