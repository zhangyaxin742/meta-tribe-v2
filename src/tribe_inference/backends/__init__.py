"""Backend registry.

Backends are constructed on demand so importing this package never pulls in
torch or the official implementation.
"""

from __future__ import annotations

from ..errors import ConfigurationError
from .base import Backend, BackendResult, ProgressFn

__all__ = ["Backend", "BackendResult", "ProgressFn", "get_backend", "register_backend",
           "available_backends"]

_OVERRIDES: dict[str, Backend] = {}


def register_backend(name: str, backend: Backend) -> None:
    """Registers a backend, used by tests to install a fake official adapter."""
    _OVERRIDES[name] = backend


def available_backends() -> tuple[str, ...]:
    return ("synthetic", "official", "visualization_fixture")


def get_backend(name: str) -> Backend:
    if name in _OVERRIDES:
        return _OVERRIDES[name]

    if name == "synthetic":
        from .synthetic import SyntheticBackend

        return SyntheticBackend()
    if name == "official":
        from .official import OfficialBackend

        return OfficialBackend()
    if name == "visualization_fixture":
        from .fixture import FixtureBackend

        return FixtureBackend()

    raise ConfigurationError(f"unknown backend {name!r}")
