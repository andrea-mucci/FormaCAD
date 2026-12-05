import json
from pathlib import Path
import tempfile
import unittest

from cadbench import view27


class Viewer(unittest.TestCase):
    def test_private_manifest_rejected_before_reading_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "viewer.html"
            (root / "manifest.json").write_text(json.dumps(dict(index="private")))
            with self.assertRaisesRegex(ValueError, "synthetic"):
                view27.render(root, output)
            self.assertFalse(output.exists())

    def test_deferred_cases_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "viewer.html"
            (root / "manifest.json").write_text(json.dumps(dict(index=None)))
            for key in view27.demo23.NAMES:
                folder = root / key
                folder.mkdir()
                (folder / "decision.json").write_text('{"action":"ask"}')
                (folder / "score.json").write_text(
                    json.dumps(dict(project=key, genus=0, scores={}, private="do not copy"))
                )
            view27.render(root, output)
            page = output.read_text()
            self.assertNotIn("do not copy", page)
            self.assertNotIn("/*DATA*/", page)
            self.assertNotIn("/*CANVAS*/", page)
            self.assertNotIn("/*CONTROLS*/", page)
            self.assertIn("Tunnel estimates", page)
            self.assertIn('"selected":null', page)
            self.assertIn("default-src 'none'", page)
            with self.assertRaises(FileExistsError):
                view27.render(root, output)
