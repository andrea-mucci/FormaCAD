import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from formacad.cli import replay_sections


class Replay(unittest.TestCase):
    def setUp(self):
        local = tempfile.TemporaryDirectory()
        self.addCleanup(local.cleanup)
        self.root = Path(local.name).resolve()
        self.config = self.root / "bindings.json"
        self.paths = {
            key: key
            for key in (
                "index_list",
                "standing",
                "extension",
                "study",
                "standing_reference",
                "extra_reference",
            )
        }
        for key in ("training", "parents", "studies"):
            self.paths[key] = [key + "1", key + "2"]
        for values in self.paths.values():
            for name in values if isinstance(values, list) else [values]:
                (self.root / name).mkdir()
        self.config.write_text(json.dumps(self.paths))

    def test_strict_ordered_relative_paths(self):
        found = replay_sections.bindings(self.config)
        self.assertEqual(found["parents"], [self.root / "parents1", self.root / "parents2"])
        for invalid in (
            dict(self.paths, ignored=True),
            dict(self.paths, parents=["parents1"] * 2),
            dict(self.paths, training=[]),
            dict(self.paths, studies="study"),
        ):
            self.config.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                replay_sections.bindings(self.config)
        self.config.write_text('{"study":".",' + json.dumps(self.paths)[1:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay_sections.bindings(self.config)

    def test_match_requires_per_case_evidence_for_both_and_counts_missing(self):
        def files(folder):
            folder.mkdir(exist_ok=True)
            for name in ("summary.json", "evidence.json"):
                (folder / name).write_text("{}")

        def sections(root, cache, parents, studies, output, device, workers):
            files(output)
            return dict(attempts=200, measured=193)

        def evaluate(**kwargs):
            files(kwargs["output"])

        for ref in ("standing_reference", "extra_reference"):
            files(self.root / ref)
        with (
            patch.object(replay_sections.training_pool, "run"),
            patch.object(replay_sections.real, "prepare") as prepare,
            patch.object(replay_sections.real, "sections", sections),
            patch.object(replay_sections.section_extension, "evaluate", evaluate),
            patch.object(
                replay_sections.section_extension,
                "verify",
                return_value=dict(attempts=24, missing=1),
            ) as verify,
        ):
            output = self.root / "result"
            result = replay_sections.replay(self.config, output, "cpu", 2)
            prepare.assert_called_once_with(self.root / "standing", output / "cache", 2)
            verify.assert_called_once()
            self.assertEqual(result["standing_missing"], 7)
            self.assertEqual(result["extra_missing"], 1)
            self.assertEqual(result, json.loads((output / "matched.json").read_text()))
            with self.assertRaises(FileExistsError):
                replay_sections.replay(self.config, output, "cpu", 2)
            for ref in ("standing_reference", "extra_reference"):
                evidence = self.root / ref / "evidence.json"
                evidence.write_text("{ }")
                failed = self.root / ("failed-" + ref)
                with self.assertRaises(ValueError):
                    replay_sections.replay(self.config, failed, "cpu", 2)
                self.assertFalse((failed / "matched.json").exists())
                evidence.write_text("{}")

    def test_failure_does_not_print_local_details(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "formacad.cli.replay_sections",
                str(self.root / "secret-input"),
                str(self.root / "output"),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("Section replay failed", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
        self.assertNotIn("secret-input", result.stderr)
