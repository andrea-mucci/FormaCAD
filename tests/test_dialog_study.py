import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from formacad.data import dialogs
from formacad.eval import dialog as study
from formacad.models import dialog


class Study(unittest.TestCase):
    def test_bytes_history_and_padding(self):
        first = ["a", "sí"]
        other = ["b", "sí"]
        self.assertFalse(torch.equal(dialog.encode(first), dialog.encode(other)))
        for invalid in (["a"], ["", "yes"], ["é" * 257, "a"]):
            with self.assertRaises(ValueError):
                dialog.encode(invalid)
        model = dialog.Dialog().eval()
        with torch.inference_mode():
            alone = model(dialog.batch([first], True))[0]
            padded = model(dialog.batch([first, ["a" * 512, "x" * 512]], True))[0]
            torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-5)
            output = model(dialog.batch([first, other], False))
            torch.testing.assert_close(output[0], output[1])

    def test_inference_refuses_reply_only_and_nonfinite_weights(self):
        model = dialog.Dialog()
        record = dict(
            schema=dialog.SCHEMA, labels=dialog.LABELS, history=False, weights=model.state_dict()
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            torch.save(record, path)
            with self.assertRaises(ValueError):
                dialog.predict(path, ["a", "b"])
            record["history"] = True
            torch.save(record, path)
            self.assertIn(dialog.predict(path, ["a", "b"])[0], dialog.LABELS)
            record["weights"]["summary"].fill_(float("nan"))
            torch.save(record, path)
            with self.assertRaises(ValueError):
                dialog.load(path)

    def test_denominators_and_export_failure(self):
        rows = dialogs.cases("test")[:8]
        predictions = [(r["label"], 0.9) for r in rows]
        predictions[0] = ("ask", 1.0)
        predictions[-1] = predictions[1]
        with patch.object(study.axial_program, "export", side_effect=ValueError):
            point, groups = study.score(rows, predictions, 0.9, {}, Path("."))
        self.assertEqual(groups, [6 / 8])
        self.assertEqual(point["wrong"], 1)
        self.assertEqual(point["opposite_both"], 0)
        self.assertEqual(point["risk"], 1 / 6)
        self.assertEqual(point["correct_withholds"], 1)
        self.assertEqual(point["step_reopened"], 0)
        self.assertEqual(point["intended_and_reopened"], 0)
        abstain, _ = study.score(rows, predictions, 0.95, {}, Path("."))
        self.assertIsNone(abstain["risk"])
        self.assertEqual(abstain["exact"], 2)
        self.assertEqual(study.interval([0, 0])["ci95"], [0, 0])

    def test_freeze_only_blank_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "panel"
            study.human_dialogs.prepare(root)
            study.freeze(root, {"test": True})
            with self.assertRaises(FileExistsError):
                study.freeze(root, {})
            (root / "writer-1.json").write_text("{}")
            with self.assertRaises(ValueError):
                study.freeze(root, {})

    def test_word_novelty_and_retrieval(self):
        train = [dict(turns=["Increase width", "yes"], label="width+")]
        rows = [dict(turns=["Raise width", "YES"])]
        self.assertEqual(study.vocabulary(train, rows, True)["word_oov"], 1 / 3)
        self.assertEqual(study.vocabulary(train, rows, False)["word_oov"], 0)
        self.assertEqual(list(study.nearest(train, rows)), [("width+", 1.0)])
