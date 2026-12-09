import ast
from contextlib import redirect_stderr, redirect_stdout
import importlib
from io import StringIO
from pathlib import Path
from shutil import which
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

scripts = str(Path(__file__).resolve().parents[1] / "scripts")
with patch.object(sys, "path", [scripts, *sys.path]):
    source_rewrite = importlib.import_module("source_rewrite")
    comments = importlib.import_module("fix_sonar_s139")
    annotations = importlib.import_module("fix_sonar_s6538")
    formatter = importlib.import_module("fix_sonar_one_statement")


class SourceRewrite(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.py"

    def test_comment_preview_and_write_keep_strings_and_directives(self):
        before = 'text = "literal # fragmento"  # comentario\nother = 1  # noqa\n'
        self.path.write_text(before)
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(source_rewrite.run(comments.move_comments, [str(self.path)], preserve_ast=True), 0)
        self.assertEqual(self.path.read_text(), before)
        self.assertIn('+text = "literal # fragmento"', output.getvalue())
        with redirect_stdout(StringIO()):
            self.assertEqual(source_rewrite.run(comments.move_comments, ["--apply", str(self.path)], preserve_ast=True), 0)
        updated = self.path.read_text()
        self.assertIn('other = 1  # noqa', updated)
        self.assertEqual(ast.dump(ast.parse(before)), ast.dump(ast.parse(updated)))

    def test_proposes_annotations_for_procedures_only(self):
        before = 'def procedure():\n    pass\ndef value():\n    return "hello"\ndef generator():\n    yield 1\n'
        after = annotations.add_procedure_annotations(self.path, before)
        self.assertIn('def procedure() -> None:', after)
        self.assertIn('def value():', after)
        self.assertIn('def generator():', after)
        ast.parse(after)

    def test_syntax_errors_and_failed_replace_preserve_original(self):
        before = 'x = 1\n'
        self.path.write_text(before)
        with redirect_stderr(StringIO()) as error:
            self.assertEqual(source_rewrite.run(lambda *_: 'def invalid(', ["--apply", str(self.path)]), 1)
        self.assertIn('Error de transformación', error.getvalue())
        with patch.object(source_rewrite.os, "replace", side_effect=OSError("disk failure")), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
            self.assertEqual(source_rewrite.run(lambda *_: 'x = 2\n', ["--apply", str(self.path)]), 1)
        self.assertIn('disk failure', error.getvalue())
        self.assertEqual(self.path.read_text(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    @skipUnless(which("ruff"), "requires Ruff")
    def test_ruff_preserves_literal_text_and_formats_valid_python(self):
        before = 'import os\nfrom typing import List\nname: List[str] = ["List[str]"]  # List[str]\n'
        after = source_rewrite.ruff_fix("UP006")(self.path, before)
        after = source_rewrite.ruff_fix("F401")(self.path, after)
        self.assertIn('name: list[str] = ["List[str]"]  # List[str]', after)
        self.assertNotIn('import os', after)
        rewritten = formatter.format_source(self.path, 'if True: print("x")\n')
        self.assertEqual(rewritten, 'if True:\n    print("x")\n')
