"""Equivalent to `wsp prepare-data`, with optional `--benchmark` selection."""

import sys

from wsp.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare-data", *sys.argv[1:]]))
