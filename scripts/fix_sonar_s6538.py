#!/usr/bin/env python3
"""Propose None annotations only for unannotated functions without a value return."""

import ast
import io
import tokenize

from source_rewrite import run


def value_return_or_yield(function):
    nodes = list(function.body)
    while nodes:
        node = nodes.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)) or isinstance(node, ast.Return) and node.value is not None:
            return True
        nodes.extend(ast.iter_child_nodes(node))
    return False


def add_procedure_annotations(_path, source):
    lines = source.splitlines(keepends=True)
    nodes = [node for node in ast.walk(ast.parse(source, type_comments=True))
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.returns is None and node.type_comment is None
             and node.lineno < node.body[0].lineno and not value_return_or_yield(node)]
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    for node in sorted(nodes, key=lambda item: item.lineno, reverse=True):
        # The last colon before the body is the signature delimiter.
        candidates = [item for item in tokens if item.string == ":" and item.type == tokenize.OP
                      and node.lineno <= item.start[0] < node.body[0].lineno]
        if candidates:
            row, column = candidates[-1].start
            lines[row - 1] = lines[row - 1][:column] + " -> None" + lines[row - 1][column:]
    return "".join(lines)


if __name__ == "__main__":
    raise SystemExit(run(add_procedure_annotations))
