import hashlib
import json
from pathlib import Path
from random import Random
import unittest

from cadbench import (
    model9,
    model11 as m,
    model11_data as data,
    model11_audit as audit,
    scaling11 as scaling,
)

ROOT = Path(__file__).resolve().parents[1]


class LongReader(unittest.TestCase):
    def test_example(self):
        for path in (m.SMALL, m.WEIGHTS):
            pred = m.predict(data.PART, path)
            self.assertEqual(pred["route"], "model11")
            self.assertEqual(pred["request"], data.target())
            self.assertEqual(m.replay(pred), data.target())
            field = pred["trace"]["pointers"]["f4_y"]
            self.assertEqual((field["owner"], field["source"]), (4, 3))
            self.assertEqual(len(field["owners"]), 5)
            a, b = pred["trace"]["evidence"]["f4_y"]["link"]
            self.assertEqual(data.PART[a:b], "same as feature 3")
            with self.assertRaises(ValueError):
                model9.replay(pred)

    def test_scope_and_incomplete_references(self):
        self.assertFalse(m.eligible("Plate 100 x 60 x 10 mm. Hole X 20 Y 3 diameter 10."))
        self.assertFalse(m.eligible(None))
        for old, new in [
            ("feature 3 diameter", "feature 4 diameter"),
            ("same as feature 3", "same as feature 7"),
            ("opposite of feature 2", "opposite of feature 6"),
            ("diameter 10", "diameter 10 or 12"),
            ("depth 4", "depth unknown"),
            ("height 5", "height 5 plus 2"),
            ("length 18", "length 18 ± 1"),
            ("Y 8 diameter", "Y 8 in diameter"),
        ]:
            self.assertIn(old, data.PART)
            with self.assertRaises(ValueError):
                m.predict(data.PART.replace(old, new), m.SMALL)

    def test_long_training_evidence(self):
        rng = Random(33)
        for n in range(4, 7):
            row = data.render(rng, ["hole"] * n)
            audit.check_labels(row)
            row["spans"]["f1_x"] = {"value": [0, 1]}
            with self.assertRaises(ValueError):
                audit.check_labels(row)

    def test_sixth_can_follow_fifth(self):
        text = (
            "Plate 218 x 80 x 10 mm. Hole X -83 Y 6 diameter 11. "
            "Window X -50 Y 4 length 16 width 10. Pocket X -17 Y 2 diameter 15 depth 4. "
            "Boss X 17 Y same as feature 2 diameter 14 height 4. "
            "Hole X 50 Y opposite of feature 4 diameter 12. "
            "Boss X 83 Y same as feature 5 diameter same as feature 5 height same as feature 4."
        )
        request = m.predict(text, m.SMALL)["request"]
        self.assertEqual(len(request["features"]), 6)
        self.assertEqual(request["relations"]["f6_y"]["source"], "f5_y")
        self.assertEqual(request["relations"]["f6_diameter"]["source"], "f5_diameter")
        self.assertEqual(request["relations"]["f6_height"]["source"], "f4_height")

    def test_published_audit(self):
        root = ROOT / "results/gen11"
        report = json.loads((root / "scaling.json").read_text())
        corpus = json.loads((root / "corpus11.json").read_text())
        self.assertEqual(corpus["training_sha256"], report["training_sha256"])
        self.assertEqual(corpus["passed"], corpus["n"])
        self.assertEqual(report["totals"], scaling.summarize(report["rows"]))
        self.assertEqual(report["totals"]["all"]["n"], 144)
        self.assertEqual(report["totals"]["geometry"]["n"], 12)
        for name, path in scaling.SIZES.items():
            checkpoint = report["checkpoints"][name]
            self.assertEqual(checkpoint["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(
                checkpoint["parameters"], sum(p.numel() for p in m.load(path)[0].parameters())
            )
            for r in report["rows"]:
                if r["geometry_probe"]:
                    self.assertEqual(scaling.evaluate(r, path, True), r["scores"][name])
