"""Holds a run in the "running" state until a sentinel file appears.

Gives browser tests a stable running state to observe and release on demand,
instead of racing a real training run. Standard library only, and the filename
does not match pytest's test_*.py collection pattern.

Usage: python hold_run.py <run_dir>
"""

import json
import os
import sys
import time

POLL_SECONDS = 0.1
TIMEOUT_SECONDS = 120.0


def write_summary(run_dir: str, status: str) -> None:
    payload = {
        "run_id": os.path.basename(run_dir.rstrip(os.sep)),
        "status": status,
        "backend": "synthetic",
        "data_source": "synthetic",
        "features_source": "synthetic_placeholder",
        "validated_on_real_fmri": False,
        "warnings": ["Test launcher fixture. No model was run."],
    }
    target = os.path.join(run_dir, "summary.json")
    temporary = f"{target}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, target)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: hold_run.py <run_dir>", file=sys.stderr)
        return 2

    run_dir = sys.argv[1]
    sentinel = os.path.join(run_dir, "release")
    deadline = time.monotonic() + TIMEOUT_SECONDS

    while not os.path.exists(sentinel):
        if time.monotonic() > deadline:
            print("hold_run timed out waiting for the release sentinel", file=sys.stderr)
            write_summary(run_dir, "failed")
            return 4
        time.sleep(POLL_SECONDS)

    write_summary(run_dir, "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
