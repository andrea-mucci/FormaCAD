from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formacad.cli import rebuild_cuts


class Rebuild(unittest.TestCase):
    def test_verify_never_generates_or_trains(self):
        root = Path("local")
        all_steps = list(rebuild_cuts.stages(root, 2, False))
        checks = list(rebuild_cuts.stages(root, 2, True))
        self.assertEqual(len(all_steps), 9)
        self.assertEqual(checks, all_steps[2::3])
        self.assertTrue(all(command[-1] == "--verify" for command in checks))
        self.assertIn(root / "expanded/study", checks[-1])
        self.assertIn(root / "original/data", checks[-1])

    def test_receipt_requires_every_artifact_and_detects_changes(self):
        with TemporaryDirectory() as tmp, patch.object(rebuild_cuts.subprocess, "run"):
            root = Path(tmp) / "study"
            with self.assertRaises(FileNotFoundError):
                rebuild_cuts.run(root, 1, False)
            self.assertFalse((root / "receipt.json").exists())
            root = Path(tmp) / "complete"

            def produce(*args, **kwargs):
                for name in ("original", "expanded", "requests"):
                    folder = root / name
                    (folder / "data").mkdir(parents=True, exist_ok=True)
                    (folder / "study").mkdir(exist_ok=True)
                    (folder / "data/manifest.json").write_text("{}")
                    for file in (
                        "summary.json",
                        "evidence.json",
                        "4601.pt",
                        "4602.pt",
                        "request.pt",
                    ):
                        (folder / "study" / file).write_text("test")

            with patch.object(rebuild_cuts.subprocess, "run", side_effect=produce):
                self.assertEqual(rebuild_cuts.run(root, 1, False)["artifacts"], 14)
            rebuild_cuts.run(root, 1, True)
            (root / "expanded/study/4601.pt").write_text("different")
            with self.assertRaises(ValueError):
                rebuild_cuts.run(root, 1, True)
            with self.assertRaises(FileExistsError):
                rebuild_cuts.run(root, 1, False)


class Evidence(unittest.TestCase):
    def test_round_trip_preserves_types_and_rejects_duplicate_keys(self):
        from formacad.data.private_io import study_results

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = (root, [(True, 1)], {2: 3, 1: 4})
            study_results(*args, verify=False)
            study_results(*args, verify=True)
            with self.assertRaises(FileExistsError):
                study_results(*args, verify=False)
            for changed in ('{"1":4,"2":3,"2":3}', '{"1":4,"2":3.0}', '{"1":4,"2":NaN}'):
                (root / "summary.json").write_text(changed)
                with self.assertRaises(ValueError):
                    study_results(*args, verify=True)
