"""Command line entry point: readiness diagnostics and the worker loop."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys

from .readiness import check_readiness
from .worker import run_worker


def _print_readiness(result) -> int:
    width = max(len(check.name) for check in result.checks)
    print(f"backend: {result.backend}")
    for check in result.checks:
        mark = "ok  " if check.ok else "FAIL"
        print(f"  [{mark}] {check.name.ljust(width)}  {check.detail}")
        if not check.ok and check.remediation:
            print(f"         -> {check.remediation}")
    print(f"\nready: {result.ready}")
    return 0 if result.ready else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tribe_inference")
    subparsers = parser.add_subparsers(dest="command", required=True)

    readiness = subparsers.add_parser("readiness", help="Report whether a backend can run here.")
    readiness.add_argument("--backend", default="official")
    readiness.add_argument("--json", action="store_true")

    worker = subparsers.add_parser("worker", help="Claim and process queued requests.")
    worker.add_argument("--queue", default=os.path.join(os.getcwd(), "queue"))
    worker.add_argument("--runs", default=os.path.join(os.getcwd(), "runs"))
    worker.add_argument("--worker-id", default=f"{socket.gethostname()}-{os.getpid()}")
    worker.add_argument("--once", action="store_true", help="Process at most one request.")

    args = parser.parse_args(argv)

    if args.command == "readiness":
        result = check_readiness(args.backend)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
            return 0 if result.ready else 1
        return _print_readiness(result)

    processed = run_worker(args.queue, args.runs, args.worker_id, once=args.once)
    print(f"processed {processed} request(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
