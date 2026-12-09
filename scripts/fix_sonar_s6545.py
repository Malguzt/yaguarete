#!/usr/bin/env python3
"""Preview Ruff's safe built-in generic type fixes."""

from source_rewrite import ruff_fix, run


if __name__ == "__main__":
    raise SystemExit(run(ruff_fix("UP006")))
