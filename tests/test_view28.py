import json
from pathlib import Path
import tempfile
import unittest

from cadbench import demo23, view28


class Viewer(unittest.TestCase):
    def test_synthetic_only_and_deferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "viewer.html"
            manifest = root / "manifest.json"
            manifest.write_text('{"index":"private"}')
            with self.assertRaisesRegex(ValueError, "synthetic"):
                view28.render(root, output)
            manifest.write_text('{"index":null}')
            for key in demo23.NAMES:
                folder = root / key
                folder.mkdir()
                (folder / "decision.json").write_text(
                    '{"action":"ask","rejections":["private note"]}'
                )
                (folder / "score.json").write_text(
                    json.dumps(dict(project=key, genus=0, scores={}))
                )
            view28.render(root, output)
            page = output.read_text()
            for token in ("{{CURRENT}}", "/*PROTECTION*/", "private note", "Gen-26"):
                self.assertNotIn(token, page)
            for token in (
                "Gen-28",
                "Gen-27",
                "Protected sections",
                "Refined curved loft",
                "default-src 'none'",
            ):
                self.assertIn(token, page)
