"""Guard the production review surface, including imports inside functions."""

import contextlib
import importlib
import io
import unittest
from unittest.mock import patch

from formacad import __main__ as entry


from scripts.check_review_imports import ROOT, graph


class ReviewBoundary(unittest.TestCase):
    def test_review_does_not_depend_on_benchmarks_or_archived_experiments(self):
        seen = graph(ROOT, entry.COMMANDS)
        for module, imports in seen.items():
            for dep in imports:
                self.assertNotIn(dep.split(".")[0], {"cadbench", "archive", "tests"}, (module, dep))
                if not dep.startswith("formacad"):
                    continue
                self.assertFalse(
                    dep.startswith(
                        ("formacad.eval", "formacad.data.sensor", "formacad.data.opposing")
                    ),
                    (module, dep),
                )
                if not module.startswith("formacad.cli."):
                    self.assertFalse(dep.startswith("formacad.cli"), (module, dep))
        self.assertIn("formacad.inspect.review_edit", seen)
        self.assertIn("formacad.models.cut_runtime", seen)
        self.assertIn("formacad.data.camera", seen)

    def test_review_commands_forward_arguments_and_help(self):
        for name, (module, _) in entry.COMMANDS.items():
            target = importlib.import_module("formacad.cli." + module)
            with self.subTest(name=name), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    entry.main([name, "--help"])
                self.assertEqual(error.exception.code, 0)
                with patch.object(target, "main") as call:
                    entry.main([name, "--reply", "example"])
                    call.assert_called_once_with(["--reply", "example"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            entry.main(["eval.occlusion"])

    def test_compatibility(self):
        from formacad.data import sensor
        from formacad.eval.bench_v1 import sensor as previous
        from formacad.cli import review_edit
        from formacad.inspect import review_edit as service

        self.assertIs(sensor, previous)
        for key in ("propose", "run", "check_reply", "spatial_proposal", "measured_proposal"):
            self.assertIs(getattr(service, key), getattr(review_edit, key))
