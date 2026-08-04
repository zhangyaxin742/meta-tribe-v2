"""Enqueue a prepared request and drain it with a one-shot worker.

The web layer writes <run_dir>/request.json and starts this script. Enqueuing
happens here rather than in Next.js so the queue's claim protocol owns the
entry for its whole lifetime, in one language.

Usage: python enqueue_run.py --queue <dir> --runs <dir> --run-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys

from tribe_inference.queue import JobQueue
from tribe_inference.worker import run_worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    run_dir = os.path.join(args.runs, args.run_id)
    request_path = os.path.join(run_dir, "request.json")
    if not os.path.exists(request_path):
        print(f"missing request.json for {args.run_id}", file=sys.stderr)
        return 2

    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)

    queue = JobQueue(args.queue)
    queue.enqueue(args.run_id, request)

    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    processed = run_worker(args.queue, args.runs, worker_id, once=True)
    if processed != 1:
        print(f"expected to process one request, processed {processed}", file=sys.stderr)
        return 3

    # The worker records failures in the queue rather than raising, so the exit
    # code has to reflect the failed bucket for the web layer to see it.
    failed = os.path.join(args.queue, "failed", f"{args.run_id}.json")
    if os.path.exists(failed):
        with open(failed, encoding="utf-8") as handle:
            record = json.load(handle)
        print(f"run failed: {record.get('error')}", file=sys.stderr)
        return 4

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
