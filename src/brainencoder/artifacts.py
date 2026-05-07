from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .config import config_hash, write_config


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id(run_name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in run_name).strip("-")
    slug = "-".join(part for part in slug.split("-") if part)[:32] or "run"
    return f"{stamp}-{slug}-{uuid4().hex[:6]}"


def prepare_run_dir(config: dict[str, Any]) -> Path:
    artifacts = config["artifacts"]
    run_id = str(artifacts.get("run_id") or "") or make_run_id(str(config["run_name"]))
    artifacts["run_id"] = run_id
    run_dir = Path(str(artifacts["runs_dir"])) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)
    write_config(run_dir / "config.resolved.yaml", config)
    return run_dir


def append_metric(run_dir: Path, record: dict[str, Any]) -> None:
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


def base_summary(config: dict[str, Any], status: str) -> dict[str, Any]:
    return {
        "run_id": config["artifacts"]["run_id"],
        "status": status,
        "created_at": utc_now(),
        "data_source": "synthetic",
        "features_source": "synthetic_placeholder",
        "validated_on_real_fmri": False,
        "config_hash": config_hash(config),
        "model": {
            "hidden_dim": config["model"]["hidden_dim"],
            "depth": config["model"]["depth"],
            "output_dim": config["model"]["output_dim"],
            "modalities": config["model"]["modalities"],
            "num_subjects": config["model"]["num_subjects"],
            "feature_hz": config["model"]["feature_hz"],
            "target_hz": config["model"]["target_hz"],
        },
        "metrics": {},
        "warnings": [
            "Synthetic placeholder features only; not validated on real fMRI.",
            "No TRIBE code or facebook/tribev2 weights are used.",
        ],
    }


def save_checkpoint(run_dir: Path, state: dict[str, np.ndarray]) -> None:
    with (run_dir / "checkpoints" / "final.pt").open("wb") as handle:
        np.savez(handle, **state)


def load_checkpoint(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "checkpoints" / "final.pt") as data:
        return {key: data[key] for key in data.files}


def save_predictions(
    run_dir: Path,
    predictions: np.ndarray,
    targets: np.ndarray,
    subject_ids: np.ndarray,
) -> None:
    np.savez(
        run_dir / "predictions" / "synthetic_eval.npz",
        predictions=predictions,
        targets=targets,
        subject_ids=subject_ids,
        timesteps=np.arange(predictions.shape[-1], dtype=np.int64),
    )
