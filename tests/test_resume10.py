import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cadbench import resume10 as r


class Resume(unittest.TestCase):
    def test_key_and_integrity(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(r.bench, "evaluate", return_value={"ok": True}) as evaluate,
        ):
            folder = Path(tmp)
            pair = ({"source": Path("demo"), "text": "a"}, {"passed": True})
            self.assertEqual(r.cached(pair, folder=folder), r.cached(pair, folder=folder))
            self.assertEqual(evaluate.call_count, 1)
            r.cached((pair[0], {"passed": False}), folder=folder)
            self.assertEqual(evaluate.call_count, 2)
            path = folder / (r.digest(pair) + ".json")
            saved = json.loads(path.read_text())
            saved["row"]["ok"] = False
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Damaged checkpoint"):
                r.cached(pair, folder=folder)
