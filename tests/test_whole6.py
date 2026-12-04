"""Check the unified path without the fallback parser."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

import torch

from cadbench import whole6 as w, whole6_data as data
from cadbench.unified_geometry import expand_parameters

EXAMPLE = (
    "Start with a plate 180 x 150 x 10 mm. "
    "Cut a rectangular window at X -30 mm and Y -32 mm with length 16 mm and width 12 mm. "
    "Make a row from feature 1 along Y, 3 positions altogether with pitch 32 mm. "
    "Bevel the top outside rim by 2 mm."
)


class WholeProgram(unittest.TestCase):
    def test_end_to_end(self):
        a = w.predict(EXAMPLE.replace(". ", ", then "))
        self.assertEqual(a["trace"]["operations"], ["plate", "rectangle", "line_y", "chamfer_top"])
        self.assertEqual(w.replay(json.loads(json.dumps(a))), a["request"])
        r = a["request"]
        self.assertEqual(len(r["features"]), 3)
        p = expand_parameters(r, dict(f1_y=-20, pitch_y=25))
        self.assertEqual((p["f2_y"], p["f3_y"]), (5, 30))
        self.assertEqual(r["features"][2]["width"], "f1_width")
        self.assertEqual(r["parameters"]["width"], 180)

    def test_values_not_in_model_input(self):
        other = EXAMPLE.replace("-32 mm", "-2.3 cm").replace("32 mm", "1 in")
        self.assertEqual(w.tokens(EXAMPLE)[0], w.tokens(other)[0])
        p = w.predict(other)["request"]["parameters"]
        self.assertEqual((p["f1_y"], p["pitch_y"]), (-23, 25.4))

    def test_causal_decoder(self):
        model, vocab = w.load()
        x = torch.tensor([[vocab[t] for t in w.tokens(EXAMPLE)[0]]])
        with torch.no_grad():
            h = model.encode(x)

            def scores(k):
                return model.decode(h, x.eq(0), torch.tensor([[0, 2, k]]))[0, :2]

            torch.testing.assert_close(scores(3), scores(4))

    def test_conflicts_abstain(self):
        for a, b in [
            ("rectangular", "oblong"),
            ("Cut", "Do not cut"),
            ("Y -32", "Y from top -32"),
            ("feature 1", "feature 2"),
            ("along Y", "along X or Y"),
            ("along Y", "along Y and X"),
            ("3 positions", "17 positions"),
            ("length 16", "length 14 mm length 16"),
            ("pitch 32", "pitch 0"),
            ("top outside", "top and bottom outside"),
            ("by 2", "by radius 2"),
        ]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                w.predict(EXAMPLE.replace(a, b))

    def test_override_cannot_repair_axis(self):
        words, values = w.tokens(EXAMPLE)
        t = deepcopy(w.predict(EXAMPLE)["trace"])
        t["operations"][2] = "line_x"
        with self.assertRaises(ValueError):
            w.evidence(words, values, t)

    def test_published_evidence(self):
        path = Path(__file__).resolve().parents[1] / "results/gen6/whole6.json"
        report = json.loads(path.read_text())
        self.assertEqual(report["weights_sha256"], sha256(w.WEIGHTS.read_bytes()).hexdigest())
        train = {tuple(r["operations"]) for r in data.training()}
        self.assertFalse(train & {tuple(r["operations"]) for r in data.evaluation()})
        for r in report["rows"]:
            if r["exact"]:
                self.assertEqual(w.replay(r), r["expected"])
                self.assertTrue(r["nominal"] and r["edited"])
