from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ConfigError, config_hash, load_config
from .training import evaluate_run, train_from_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brainencoder")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    validate.add_argument("path")

    train = subparsers.add_parser("train")
    train.add_argument("--config", required=True)

    evaluate = subparsers.add_parser("eval")
    evaluate.add_argument("--run", required=True)

    inspect = subparsers.add_parser("inspect-run")
    inspect.add_argument("path")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_config(args.path)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "run_name": config["run_name"],
                        "config_hash": config_hash(config),
                        "modalities": config["model"]["modalities"],
                        "hidden_dim": config["model"]["hidden_dim"],
                        "output_dim": config["model"]["output_dim"],
                        "num_subjects": config["model"]["num_subjects"],
                        "data_source": "synthetic",
                        "validated_on_real_fmri": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "train":
            run_dir = train_from_config(args.config)
            print(f"Synthetic baseline completed: {run_dir}")
            return 0
        if args.command == "eval":
            print(json.dumps(evaluate_run(args.run), indent=2, sort_keys=True))
            return 0
        if args.command == "inspect-run":
            return inspect_run(args.path)
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1
    return 1


def inspect_run(path: str) -> int:
    run_dir = Path(path)
    if not run_dir.exists():
        print(f"Run not found: {run_dir}")
        return 1
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        print(f"Missing summary.json in {run_dir}")
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"Run: {summary.get('run_id')}")
    print(f"Status: {summary.get('status')}")
    print(f"Data: {summary.get('data_source')} / {summary.get('features_source')}")
    print(f"Validated on real fMRI: {summary.get('validated_on_real_fmri')}")
    metrics = summary.get("metrics") or {}
    if metrics:
        print(f"Final MSE: {metrics.get('final_val_mse')}")
        print(f"Final Pearson: {metrics.get('final_val_pearson')}")
    if "error" in summary:
        print(f"Error: {summary['error'].get('message')}")
    artifacts = summary.get("artifacts") or {}
    for label, rel_path in artifacts.items():
        print(f"{label}: {run_dir / rel_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
