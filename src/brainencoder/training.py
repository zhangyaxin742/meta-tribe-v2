from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    append_metric,
    base_summary,
    load_checkpoint,
    prepare_run_dir,
    save_checkpoint,
    save_predictions,
    utc_now,
    write_summary,
)
from .config import load_config
from .data import first_batch_hash, make_synthetic_split
from .metrics import ensure_finite, mse, pearson
from .model import BrainEncoderModel


def train_from_config(config_path: str | Path) -> Path:
    config = load_config(config_path)
    run_dir = prepare_run_dir(config)
    summary = base_summary(config, "running")
    summary["started_at"] = utc_now()
    write_summary(run_dir, summary)

    started = time.perf_counter()
    try:
        teacher = BrainEncoderModel(config, seed_offset=9000, head_scale=0.08)
        student = BrainEncoderModel(config, seed_offset=100, head_scale=0.0)
        train_split = make_synthetic_split(config, "train", teacher)
        val_split = make_synthetic_split(config, "val", teacher)
        summary["first_batch_hash"] = first_batch_hash(train_split)
        write_summary(run_dir, summary)

        epochs = int(config["training"]["epochs"])
        batch_size = int(config["training"]["batch_size"])
        learning_rate = float(config["training"]["learning_rate"])
        step = 0
        first_val_mse: float | None = None
        best_val_mse = float("inf")
        best_step = 0

        for epoch in range(1, epochs + 1):
            train_losses: list[float] = []
            train_corrs: list[float] = []
            for features, subjects, targets in train_split.batches(
                batch_size, int(config["seed"]) + epoch
            ):
                predictions = student.train_head_batch(
                    features, subjects, targets, learning_rate
                )
                loss = mse(predictions, targets)
                corr = pearson(predictions, targets)
                ensure_finite("loss", loss)
                train_losses.append(loss)
                train_corrs.append(corr)
                step += 1

            val_predictions = student.forward(
                val_split.features, val_split.subject_ids, val_split.targets.shape[-1]
            )
            val_mse = mse(val_predictions, val_split.targets)
            val_pearson = pearson(val_predictions, val_split.targets)
            ensure_finite("val_mse", val_mse)
            if first_val_mse is None:
                first_val_mse = val_mse
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_step = step
            elapsed = time.perf_counter() - started
            append_metric(
                run_dir,
                {
                    "event": "train_step_logged",
                    "step": step,
                    "epoch": epoch,
                    "split": "train",
                    "mse": float(np.mean(train_losses)),
                    "pearson": float(np.mean(train_corrs)),
                    "lr": learning_rate,
                    "elapsed_seconds": elapsed,
                },
            )
            append_metric(
                run_dir,
                {
                    "event": "train_step_logged",
                    "step": step,
                    "epoch": epoch,
                    "split": "val",
                    "mse": val_mse,
                    "pearson": val_pearson,
                    "lr": learning_rate,
                    "elapsed_seconds": elapsed,
                },
            )
            print(
                f"epoch={epoch} step={step} val_mse={val_mse:.6f} "
                f"val_pearson={val_pearson:.4f}",
                flush=True,
            )

        final_predictions = student.forward(
            val_split.features, val_split.subject_ids, val_split.targets.shape[-1]
        )
        final_val_mse = mse(final_predictions, val_split.targets)
        final_val_pearson = pearson(final_predictions, val_split.targets)
        save_checkpoint(run_dir, student.state_dict())
        save_predictions(run_dir, final_predictions, val_split.targets, val_split.subject_ids)

        summary.update(
            {
                "status": "completed",
                "completed_at": utc_now(),
                "duration_seconds": time.perf_counter() - started,
                "metrics": {
                    "initial_val_mse": first_val_mse,
                    "final_val_mse": final_val_mse,
                    "final_val_pearson": final_val_pearson,
                    "best_val_mse": best_val_mse,
                    "best_step": best_step,
                },
                "artifacts": {
                    "config": "config.resolved.yaml",
                    "metrics": "metrics.jsonl",
                    "checkpoint": "checkpoints/final.pt",
                    "predictions": "predictions/synthetic_eval.npz",
                },
            }
        )
        write_summary(run_dir, summary)
        return run_dir
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        summary["completed_at"] = utc_now()
        write_summary(run_dir, summary)
        raise
    except Exception as exc:
        summary["status"] = "failed"
        summary["completed_at"] = utc_now()
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
        write_summary(run_dir, summary)
        raise


def evaluate_run(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir)
    summary_path = path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing run summary: {summary_path}")
    state = load_checkpoint(path)
    if "head_weight" not in state:
        raise ValueError("Checkpoint is missing head_weight.")
    predictions_path = path / "predictions" / "synthetic_eval.npz"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions: {predictions_path}")
    with np.load(predictions_path) as data:
        predictions = data["predictions"]
        targets = data["targets"]
    result = {
        "evaluated_at": utc_now(),
        "mse": mse(predictions, targets),
        "pearson": pearson(predictions, targets),
    }
    (path / "eval_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result
