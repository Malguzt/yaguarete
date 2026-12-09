#!/usr/bin/env python3
"""Preview Ruff's safe unused-import fixes."""

from source_rewrite import ruff_fix, run


if __name__ == "__main__":
    raise SystemExit(run(ruff_fix("F401")))
