"""A file-backed job queue with an atomic, exclusive-create claim.

The mutex is ``os.open(..., O_CREAT | O_EXCL)`` on a per-run claim file. That
maps to CREATE_NEW on Windows and O_EXCL on POSIX, and on both it either
creates the file or raises FileExistsError - never both.

Rename is deliberately *not* the lock. The intuitive protocol - every worker
renames the same pending file to a destination unique to itself, so only one
can win - does not hold on Windows: two concurrent ``os.rename`` calls from
the same source can both return success, with only one destination actually
materialising. Measured on Windows 10 with CPython 3.14; see
docs/decisions/001-file-backed-inference-queue.md. Removing the pending entry
is therefore bookkeeping that happens *after* the claim, not the claim itself.

The queue directory must live on one filesystem - rename is not atomic across
volumes.

Liveness is a heartbeat file, deliberately not ``os.kill(pid, 0)``: on Windows
Python maps signal 0 onto a process-terminating path.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from .errors import QueueError

PENDING = "pending"
CLAIMED = "claimed"
DONE = "done"
FAILED = "failed"
WORKERS = "workers"

HEARTBEAT_SECONDS = 5.0
STALE_AFTER_HEARTBEATS = 3
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class QueueEntry:
    run_id: str
    sequence: int
    attempt: int
    payload: dict

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "sequence": self.sequence,
            "attempt": self.attempt,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QueueEntry":
        return cls(
            run_id=str(data["run_id"]),
            sequence=int(data["sequence"]),
            attempt=int(data.get("attempt", 0)),
            payload=dict(data.get("payload") or {}),
        )


def _write_atomic(path: str, payload: dict) -> None:
    temporary = f"{path}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _unlink_quietly(path: str, attempts: int = 20) -> bool:
    """Removes a file, tolerating a concurrent reader.

    Windows refuses to delete an open file (WinError 32), and another worker
    may have this entry open while deciding whether to claim it. Retry briefly,
    then give up: a leftover pending entry is skipped on the next scan because
    the run is already claimed or settled.
    """
    for attempt in range(attempts):
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            time.sleep(0.005 * (attempt + 1))
        except OSError:
            return False
    return False


class JobQueue:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = os.fspath(root)
        for name in (PENDING, CLAIMED, DONE, FAILED, WORKERS):
            os.makedirs(os.path.join(self.root, name), exist_ok=True)

    def _dir(self, name: str) -> str:
        return os.path.join(self.root, name)

    # -- producing ---------------------------------------------------------

    def _next_sequence(self) -> int:
        """Monotonic enough for FIFO ordering; ties break on run id."""
        existing = [
            int(name.split("-", 1)[0])
            for name in os.listdir(self._dir(PENDING))
            if name.split("-", 1)[0].isdigit()
        ]
        return max(existing, default=0) + 1

    def enqueue(self, run_id: str, payload: dict, *, attempt: int = 0) -> QueueEntry:
        if not run_id or os.sep in run_id or "/" in run_id or ".." in run_id:
            raise QueueError("run_id is not a safe queue key")
        sequence = self._next_sequence()
        entry = QueueEntry(run_id=run_id, sequence=sequence, attempt=attempt, payload=payload)
        # The zero-padded sequence makes a lexical sort a FIFO sort.
        name = f"{sequence:012d}-{run_id}.json"
        _write_atomic(os.path.join(self._dir(PENDING), name), entry.to_dict())
        return entry

    # -- consuming ---------------------------------------------------------

    def _claim_path(self, run_id: str) -> str:
        return os.path.join(self._dir(CLAIMED), f"{run_id}.json")

    def _is_settled(self, run_id: str) -> bool:
        return any(
            os.path.exists(os.path.join(self._dir(bucket), f"{run_id}.json"))
            for bucket in (DONE, FAILED)
        )

    def claim(self, worker_id: str) -> QueueEntry | None:
        """Claims the oldest pending entry, or returns None."""
        for name in sorted(os.listdir(self._dir(PENDING))):
            if not name.endswith(".json"):
                continue
            source = os.path.join(self._dir(PENDING), name)
            run_id = name.split("-", 1)[1].removesuffix(".json")

            # A pending entry can outlive its claim if the delete below lost a
            # race with a concurrent reader. Skip and tidy it rather than
            # handing the same run out twice.
            if os.path.exists(self._claim_path(run_id)) or self._is_settled(run_id):
                _unlink_quietly(source, attempts=1)
                continue

            try:
                entry = QueueEntry.from_dict(_read_json(source))
            except (OSError, ValueError, KeyError):
                continue

            # The exclusive create is the mutex. Exactly one caller gets past
            # this line for a given run id.
            try:
                descriptor = os.open(
                    self._claim_path(run_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY
                )
            except (FileExistsError, OSError):
                continue

            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(
                        entry.to_dict() | {"worker_id": worker_id, "claimed_at": time.time()},
                        handle,
                        indent=2,
                    )
            except OSError:
                self._release(run_id)
                continue

            # Re-check now that the claim is held. The earlier check could have
            # run before another worker settled this run and released its
            # claim, which would otherwise hand the same run out twice.
            # _settle writes the done/failed record *before* releasing, so
            # holding the claim and seeing that record means we are too late.
            if self._is_settled(run_id):
                self._release(run_id)
                _unlink_quietly(source, attempts=1)
                continue

            # Bookkeeping, after the claim is already ours.
            _unlink_quietly(source)
            return entry
        return None

    def _release(self, run_id: str) -> None:
        _unlink_quietly(self._claim_path(run_id))

    def complete(self, entry: QueueEntry, worker_id: str) -> None:
        self._settle(entry, worker_id, DONE, {})

    def fail(self, entry: QueueEntry, worker_id: str, error: dict) -> None:
        self._settle(entry, worker_id, FAILED, {"error": error})

    def _settle(self, entry: QueueEntry, worker_id: str, bucket: str, extra: dict) -> None:
        record = entry.to_dict() | extra | {"worker_id": worker_id, "settled_at": time.time()}
        _write_atomic(os.path.join(self._dir(bucket), f"{entry.run_id}.json"), record)
        self._release(entry.run_id)

    # -- liveness and recovery --------------------------------------------

    def heartbeat(self, worker_id: str) -> None:
        path = os.path.join(self._dir(WORKERS), f"{worker_id}.alive")
        _write_atomic(path, {"worker_id": worker_id, "at": time.time()})

    def _worker_is_alive(self, worker_id: str) -> bool:
        path = os.path.join(self._dir(WORKERS), f"{worker_id}.alive")
        try:
            age = time.time() - os.path.getmtime(path)
        except OSError:
            return False
        return age <= HEARTBEAT_SECONDS * STALE_AFTER_HEARTBEATS

    def recover_stale(self) -> list[str]:
        """Requeues entries whose worker stopped heartbeating.

        Returns the run ids that were recovered or abandoned.
        """
        touched: list[str] = []
        for name in sorted(os.listdir(self._dir(CLAIMED))):
            if not name.endswith(".json"):
                continue
            source = os.path.join(self._dir(CLAIMED), name)
            try:
                record = _read_json(source)
                entry = QueueEntry.from_dict(record)
            except (OSError, ValueError, KeyError):
                continue

            worker_id = str(record.get("worker_id", ""))
            if self._worker_is_alive(worker_id):
                continue

            attempt = entry.attempt + 1
            if attempt > MAX_ATTEMPTS:
                self._settle(
                    entry,
                    worker_id,
                    FAILED,
                    {"error": {"code": "worker_lost", "detail": "exceeded retry attempts"}},
                )
            else:
                self.enqueue(entry.run_id, entry.payload, attempt=attempt)
                self._release(entry.run_id)
            touched.append(entry.run_id)
        return touched

    # -- inspection --------------------------------------------------------

    def counts(self) -> dict[str, int]:
        return {
            bucket: len([n for n in os.listdir(self._dir(bucket)) if n.endswith(".json")])
            for bucket in (PENDING, CLAIMED, DONE, FAILED)
        }
