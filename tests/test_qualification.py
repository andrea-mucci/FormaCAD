import tempfile
import unittest
from pathlib import Path

from cadbench.fixtures import write_json
from cadbench.phase1 import fingerprint
from cadbench.qualify_sketches import qualify


class QualificationTests(unittest.TestCase):
    def test_repeat_and_both_exports_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = dict(
                path="sample.FCStd",
                sha256="source",
                previous_grade="B",
                grade="A",
                history_scope="original_constraints",
                tested_patches=[{"width": 4}, {"height": 8}],
                constraint_audit={"states": 3},
            )
            write_json(root / "comparison.json", dict(records=[item]))
            exports = []
            for name in ("part.py", "native/part.FCStd"):
                path = root / "converted/00000" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
                exports.append(dict(ok=True, passed=3, sha256=fingerprint(path)))
            write_json(root / "roundtrip.json", dict(records=exports))
            trial = dict(sha256="source", attempts=20, failures=[])
            report = dict(repeats=10, records=[trial])
            self.assertEqual(qualify(root, report)["upgraded"], 1)
            trial["attempts"] = 19
            self.assertEqual(qualify(root, report)["upgraded"], 0)
            trial["attempts"] = 20
            trial["failures"] = [dict(trial=2)]
            self.assertEqual(qualify(root, report)["upgraded"], 0)
            trial["failures"] = []
            path.write_text("modified")
            self.assertEqual(qualify(root, report)["upgraded"], 0)
            trial["sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "does not match"):
                qualify(root, report)
