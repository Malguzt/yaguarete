"""Preview and apply validated Python source transformations."""

import argparse
import ast
from difflib import unified_diff
from io import BytesIO
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from tokenize import detect_encoding


def atomic_write(path, content, encoding, original):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(content.encode(encoding))
            output.flush()
            os.fsync(output.fileno())
        temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        if path.is_symlink() or path.read_bytes() != original:
            raise OSError(f"{path} cambió desde la previsualización")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(transform, argv=None, *, preserve_ast=False):
    parser = argparse.ArgumentParser(description="Previsualiza cambios en archivos Python")
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("src")])
    parser.add_argument("--apply", action="store_true", help="Escribe los cambios previsualizados")
    args = parser.parse_args(argv)
    files = set()
    for path in args.paths:
        if not path.exists():
            parser.error(f"No existe {path}")
        files.update(path.rglob("*.py") if path.is_dir() else [path])
    pending = []
    try:
        for path in sorted(files):
            if path.is_symlink():
                continue
            original = path.read_bytes()
            encoding, _ = detect_encoding(BytesIO(original).readline)
            before = original.decode(encoding)
            old_tree = ast.parse(before, filename=str(path), type_comments=True)
            after = transform(path, before)
            if before == after:
                continue
            new_tree = ast.parse(after, filename=str(path), type_comments=True)
            if preserve_ast and ast.dump(old_tree) != ast.dump(new_tree):
                raise ValueError(f"{path}: la transformación altera el código")
            sys.stdout.writelines(unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                               str(path), str(path)))
            pending.append((path, after, encoding, original))
        if args.apply:
            for change in pending:
                atomic_write(*change)
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Error de transformación: {error}", file=sys.stderr)
        return 1
    return 0


def ruff_fix(rule):
    def transform(path, source):
        lint = subprocess.run(
            ["ruff", "check", "--isolated", "--target-version", "py311", "--select", rule, "--fix", "--stdin-filename", str(path), "-"],
            input=source, capture_output=True, text=True,
        )
        if lint.returncode not in (0, 1):
            raise subprocess.CalledProcessError(lint.returncode, lint.args, stderr=lint.stderr)
        return lint.stdout
    return transform
