"""Fails a run deterministically.

Gives browser tests a stable failed state to assert on, including after a page
reload. Standard library only, and the filename does not match pytest's
test_*.py collection pattern.

Usage: python fail_run.py <run_dir>
"""

import sys

EXIT_CODE = 3


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: fail_run.py <run_dir>", file=sys.stderr)
        return 2

    # Goes to stderr.log, which is not a served artifact.
    print("fail_run fixture: deliberate failure", file=sys.stderr)
    return EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
