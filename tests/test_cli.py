import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from gammaconv.__main__ import main


class CommandTests(unittest.TestCase):
    def test_help(self):
        for args, expected in [
            ([], ("daily", "hourly")),
            (["daily"], ("--models", "--fractions")),
            (["hourly"], ("--validation", "--test")),
        ]:
            argv = ["gammaconv", *args, "--help"]
            output = io.StringIO()
            with self.subTest(args=args), patch.object(sys, "argv", argv):
                with redirect_stdout(output), self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 0)
                self.assertIs(sys.argv, argv)
                for token in expected:
                    self.assertIn(token, output.getvalue())

    def test_forward_options(self):
        for name, module in [("daily", "experiment"), ("hourly", "hourly.experiment")]:
            options = ["--epochs", "2", "--out", "path with spaces"]
            with (
                self.subTest(name=name),
                patch.object(sys, "argv", ["gc", name, *options]),
                patch(f"gammaconv.{module}.main", lambda: sys.argv[1:]),
            ):
                self.assertEqual(main(), options)
