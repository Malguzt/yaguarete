from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from unittest import TestCase
from unittest.mock import patch

from requests.exceptions import ConnectTimeout, ReadTimeout

from scripts import sonar_issues


class SonarTimeout(TestCase):
    def test_all_commands_use_the_same_connection_and_read_timeout(self):
        for args in (["--list"], ["--keys"], ["--detail", "one"], ["--top", "3"]):
            with self.subTest(args=args), patch.dict(os.environ, {"SONAR_TOKEN": "test"}), \
                    patch("scripts.sonar_issues.requests.Session") as session, redirect_stdout(StringIO()):
                get = session.return_value.__enter__.return_value.get
                get.return_value.json.return_value = {"issues": []}
                self.assertEqual(sonar_issues.main(args), 0)
                self.assertEqual(get.call_args.kwargs["timeout"], (3.05, 15))

    def test_connection_and_read_timeout_return_failure(self):
        for error_type in (ConnectTimeout, ReadTimeout):
            with self.subTest(error_type=error_type), patch.dict(os.environ, {"SONAR_TOKEN": "test"}), \
                    patch("scripts.sonar_issues.requests.Session") as session, redirect_stderr(StringIO()) as error:
                session.return_value.__enter__.return_value.get.side_effect = error_type("timeout")
                self.assertEqual(sonar_issues.main(["--keys"]), 1)
                self.assertIn("timeout", error.getvalue())
