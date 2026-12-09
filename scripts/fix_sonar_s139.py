#!/usr/bin/env python3
"""Move ordinary trailing comments on single-line statements."""

import ast
import io
import tokenize

from source_rewrite import run


def move_comments(_path, source):
    lines = source.splitlines(keepends=True)
    statement_lines = {node.lineno for node in ast.walk(ast.parse(source))
                       if isinstance(node, ast.stmt) and node.lineno == node.end_lineno}
    comments = [item for item in tokenize.generate_tokens(io.StringIO(source).readline)
                if item.type == tokenize.COMMENT and item.start[0] in statement_lines]
    for item in reversed(comments):
        row, column = item.start
        code = lines[row - 1][:column].rstrip()
        word = item.string[1:].strip().lower()
        if not code or word.startswith(("type:", "noqa", "fmt:", "pylint:", "pragma:", "nosec")):
            continue
        indent = code[:len(code) - len(code.lstrip())]
        newline = "\r\n" if lines[row - 1].endswith("\r\n") else "\n"
        ending = newline if lines[row - 1].endswith("\n") else ""
        lines[row - 1] = indent + item.string + newline + code + ending
    return "".join(lines)


if __name__ == "__main__":
    raise SystemExit(run(move_comments, preserve_ast=True))
