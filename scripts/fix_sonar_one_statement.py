#!/usr/bin/env python3
"""Preview compound statements split by the maintained Python formatter."""

import subprocess

from source_rewrite import run


def format_source(path, source):
    return subprocess.run(
        ["ruff", "format", "--isolated", "--stdin-filename", str(path), "-"],
        input=source, capture_output=True, text=True, check=True,
    ).stdout


if __name__ == "__main__":
    raise SystemExit(run(format_source, preserve_ast=True))
