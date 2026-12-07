import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from formacad.cli.compare_cuts import compare
from formacad.cli.rebuild_cuts import hashes


class Compare(unittest.TestCase):
    def test_separate_evidence_and_actual_bytes_required(self):
        with TemporaryDirectory() as tmp:
            new, old = (Path(tmp) / name for name in ("new", "old"))
            for group in ("original", "expanded", "requests"):
                folder = new / "cuts" / group
                (folder / "data").mkdir(parents=True)
                (folder / "data/manifest.json").write_text("{}")
                (folder / "study").mkdir()
                for name in ("summary.json", "evidence.json", "4601.pt", "4602.pt", "request.pt"):
                    (folder / "study" / name).write_text(name)
            receipt = new / "cuts/receipt.json"
            receipt.write_text(json.dumps(hashes(new / "cuts")))
            for name in (
                "panel/manifest.json",
                "study/summary.json",
                "study/evidence.json",
                "review/summary.json",
            ):
                (new / name).parent.mkdir(exist_ok=True)
                (new / name).write_text("{}")
            shutil.copytree(new, old)
            args = [old / name for name in ("cuts", "panel", "study", "review")]
            self.assertEqual(
                compare(new, *args),
                dict(training_artifacts=14, evaluation_artifacts=4, identical=True),
            )
            with self.assertRaises(ValueError):
                compare(old, *args)
            linked = new / "cuts/original/study/summary.json"
            linked.unlink()
            linked.hardlink_to(old / linked.relative_to(new))
            with self.assertRaises(ValueError):
                compare(new, *args)
            linked.unlink()
            shutil.copyfile(old / linked.relative_to(new), linked)
            (new / "study/evidence.json").write_text("{ }")
            with self.assertRaises(ValueError):
                compare(new, *args)
            (new / "study/evidence.json").write_text("{}")
            (new / "cuts/expanded/study/4601.pt").write_text("different")
            with self.assertRaises(ValueError):
                compare(new, *args)
            receipt.write_text(json.dumps(hashes(new / "cuts")))
            with self.assertRaises(ValueError):
                compare(new, *args)
