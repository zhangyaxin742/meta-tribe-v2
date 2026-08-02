# 001: Claim queued inference work with an exclusive create, not a rename

**Date:** 2026-08-02
**Status:** accepted

## Context

Next.js must not own heavyweight inference in a request-lifetime subprocess, so
runs are queued to disk and a separate worker claims them. Two workers must
never process the same run: inference is expensive, and a double-claim would
also mean two processes writing the same run directory.

The implementation plan specified a rename-based claim, on the standard
argument that **the source name is the lock** - every worker renames the same
pending file to a destination unique to itself, and the filesystem lets exactly
one succeed because the source disappears.

## What we measured

That argument does not hold on Windows.

Under contention on Windows 10 with CPython 3.14, two concurrent `os.rename`
calls from the same source **both returned success**, and only one destination
file materialised:

```
WIN  w2 name=...run_002.json existed_before=True dst=run_002.w2.json dst_now_exists=False
WIN  w0 name=...run_002.json existed_before=True dst=run_002.w0.json dst_now_exists=True
```

A 24-entry queue drained by 6 threads produced 65 claims for 24 entries.
Windows also raised `PermissionError` rather than `FileNotFoundError` for some
losers, and refused to delete a pending file that another thread had open
(`WinError 32`).

## Decision

The mutex is `os.open(claim_path, O_CREAT | O_EXCL | O_WRONLY)` on a per-run
claim file. That maps to `CREATE_NEW` on Windows and `O_EXCL` on POSIX, and on
both it either creates the file or raises `FileExistsError` - never both.

Consequences of that change:

- The claim file is keyed by run id alone, not by run id and worker id. With
  exclusive create, a shared name is correct: contention *must* fail rather
  than overwrite.
- Removing the pending entry is bookkeeping that happens *after* the claim, and
  is allowed to fail. A leftover pending entry is skipped on the next scan.
- `claim` re-checks the done and failed buckets *after* acquiring the claim.
  Without it, a worker could pass the settled check, then acquire the claim
  after another worker settled and released, and process the run twice.
  `_settle` writes the done record before releasing, so this ordering is safe.
- Liveness is a heartbeat file, not `os.kill(pid, 0)`: on Windows, Python maps
  signal 0 onto a process-terminating path.
- The queue directory must live on one filesystem.

## Verification

`tests/test_tribe_queue.py` covers FIFO order, a single winner among eight
threads contending for one entry, exact-once draining with completion
interleaved, restart recovery, and the retry cap.

The double-claim reproduced roughly one round in three, so a single round is
not sufficient evidence: `test_contention_stays_exact_across_repeated_rounds`
runs six rounds. The fix was additionally stress-tested over 40 rounds of 40
entries against 10 threads with zero duplicates and zero losses.

## Alternatives rejected

- **A lock library.** Adds a dependency to a package that is otherwise standard
  library plus NumPy, for a primitive the OS already provides.
- **A rename plus a post-condition existence check.** Would probably work, but
  it makes correctness depend on reasoning about an operation we just measured
  behaving non-atomically. Exclusive create is atomic by specification.
- **A database.** Far more operational surface than a local prototype needs.
