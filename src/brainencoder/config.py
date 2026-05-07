from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when an experiment config cannot be used safely."""


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value == "":
        return ""
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None", "~"}:
        return None
    if value.startswith("[") or value.startswith("{"):
        return ast.literal_eval(value)
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    lines = text.splitlines()
    for raw_line in lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if ":" not in line:
            raise ConfigError(f"Config parse error near line: {raw_line}")
        key, raw_value = line.split(":", 1)
        key = key.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if raw_value.strip() == "":
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(raw_value)
    return root


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    text = config_path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = _parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ConfigError("Config root must be an object.")
    return validate_config(data)


def write_config(path: str | Path, config: dict[str, Any]) -> None:
    Path(path).write_text(_dump_yaml(config), encoding="utf-8")


def _dump_yaml(value: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, dict):
                lines.append(f"{pad}{key}:")
                lines.append(_dump_yaml(item, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_format_scalar(item)}")
        return "\n".join(lines) + ("\n" if indent == 0 else "")
    return f"{pad}{_format_scalar(value)}"


def _format_scalar(value: Any) -> str:
    if isinstance(value, str):
        if value == "" or any(ch in value for ch in [":", "#", "[", "]", "{", "}"]):
            return json.dumps(value)
        return value
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(raw)
    required = ["run_name", "seed", "model", "synthetic", "training", "artifacts"]
    for key in required:
        if key not in cfg:
            raise ConfigError(f"Missing config field: {key}")

    if cfg.get("device", "auto") not in {"auto", "cpu", "cuda"}:
        raise ConfigError("device must be one of: auto, cpu, cuda.")

    model = cfg["model"]
    synthetic = cfg["synthetic"]
    training = cfg["training"]
    artifacts = cfg["artifacts"]

    _require_positive_int(model, "hidden_dim")
    _require_positive_int(model, "depth")
    _require_positive_int(model, "num_heads")
    _require_positive_int(model, "output_dim")
    _require_positive_int(model, "num_subjects")
    _require_positive_float(model, "feature_hz")
    _require_positive_float(model, "target_hz")
    _require_nonnegative_float(model, "hrf_offset_seconds")
    if model["hidden_dim"] % model["num_heads"] != 0:
        raise ConfigError("model.hidden_dim must be divisible by model.num_heads.")
    modalities = model.get("modalities")
    if not isinstance(modalities, list) or not modalities:
        raise ConfigError("model.modalities must be a non-empty list.")

    for key in ["num_subjects", "num_train_samples", "num_val_samples"]:
        _require_positive_int(synthetic, key)
    for key in ["segment_seconds", "feature_hz", "target_hz"]:
        _require_positive_float(synthetic, key)
    _require_nonnegative_float(synthetic, "noise_std")
    if synthetic["num_subjects"] != model["num_subjects"]:
        raise ConfigError("synthetic.num_subjects must match model.num_subjects.")
    if synthetic["feature_hz"] != model["feature_hz"]:
        raise ConfigError("synthetic.feature_hz must match model.feature_hz.")
    if synthetic["target_hz"] != model["target_hz"]:
        raise ConfigError("synthetic.target_hz must match model.target_hz.")

    feature_dims = synthetic.get("feature_dims")
    num_layers = synthetic.get("num_layers")
    if not isinstance(feature_dims, dict) or not isinstance(num_layers, dict):
        raise ConfigError("synthetic.feature_dims and synthetic.num_layers must be objects.")
    for modality in modalities:
        if modality not in feature_dims:
            raise ConfigError(f"Missing synthetic.feature_dims.{modality}.")
        if modality not in num_layers:
            raise ConfigError(f"Missing synthetic.num_layers.{modality}.")
        if int(feature_dims[modality]) <= 0:
            raise ConfigError(f"synthetic.feature_dims.{modality} must be positive.")
        if int(num_layers[modality]) <= 0:
            raise ConfigError(f"synthetic.num_layers.{modality} must be positive.")

    for key in ["epochs", "batch_size"]:
        _require_positive_int(training, key)
    _require_positive_float(training, "learning_rate")

    runs_dir = str(artifacts.get("runs_dir", ""))
    if not runs_dir:
        raise ConfigError("artifacts.runs_dir is required.")
    lowered = json.dumps(cfg).lower().replace("\\", "/")
    forbidden = ["data/raw", "private", "patient", "phi"]
    if any(item in lowered for item in forbidden):
        raise ConfigError("Real data ingestion is not supported in this feature slice.")

    cfg.setdefault("device", "auto")
    artifacts.setdefault("run_id", "")
    synthetic.setdefault("upload_metadata_uri", "")
    return cfg


def _require_positive_int(section: dict[str, Any], key: str) -> None:
    if key not in section or int(section[key]) <= 0:
        raise ConfigError(f"{key_path(section, key)} must be a positive integer.")
    section[key] = int(section[key])


def _require_positive_float(section: dict[str, Any], key: str) -> None:
    if key not in section or float(section[key]) <= 0:
        raise ConfigError(f"{key_path(section, key)} must be positive.")
    section[key] = float(section[key])


def _require_nonnegative_float(section: dict[str, Any], key: str) -> None:
    if key not in section or float(section[key]) < 0:
        raise ConfigError(f"{key_path(section, key)} must be non-negative.")
    section[key] = float(section[key])


def key_path(_section: dict[str, Any], key: str) -> str:
    return key


def config_hash(config: dict[str, Any]) -> str:
    import hashlib

    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
