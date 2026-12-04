"""Verify exact numeric copying, fallback disclosure and neural decision dependence."""

from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

import torch

from cadbench import example4, ops5 as o, ops5_data as data


class AdvancedDecoder(unittest.TestCase):
    def test_original_and_novel(self):
        body, spec, finish, trace = o.split(example4.PLATE)
        self.assertEqual(body, "Plate 160 x 120 x 10 mm.")
        self.assertEqual(spec["pattern"]["counts"], dict(x=3, y=2))
        self.assertEqual((finish["edges"], finish["kind"]), ("vertical", "fillet"))
        self.assertEqual([row["source"] for row in trace], ["neural"] * 3)
        _, p, t = o.decode(
            "Tile feature 2 in 3 columns and 2 rows with X spacing -1.125 in and Y spacing 3.75 cm"
        )
        self.assertEqual(p, dict(index=2, counts=dict(x=3, y=2), pitch=dict(x=-28.575, y=37.5)))
        self.assertEqual(t["copies"]["px"], "-1.125 in")
        _, f, _ = o.decode("On the upper outside edges apply a 2 mm bevel")
        self.assertEqual((f["edges"], f["kind"]), ("top", "chamfer"))

    def test_abstention_and_fallback_are_observable(self):
        model, vocab = o.load()
        empty = deepcopy(model)
        with torch.no_grad():
            empty.head.weight.zero_()
            empty.head.bias.zero_()
        with patch.object(o, "load", return_value=(empty, vocab)):
            with self.assertRaisesRegex(ValueError, "Uncertain"):
                o.decode("On the upper outside edges apply a 2 mm bevel")
            trace = o.split(example4.PLATE)[-1]
            self.assertEqual([row["source"] for row in trace], ["gen4"] * 3)

    def test_rejections(self):
        for text in [
            "Tile feature 1 in 7 columns and 3 rows with X spacing 20 mm and Y spacing 20 mm",
            "Repeat feature 1 along X, 3 instances, pitch 0 mm",
            "Rectangular window, X 12 mm, Y 5 mm, width 4 mm, width 6 mm",
            "On the top and bottom edges apply a 2 mm bevel",
            "Do not fillet the four outside vertical edges to radius 2 mm",
            "Fillet the four outside vertical edges to radius 2 mm. Repeat feature 1 along X, 3 instances, pitch 40 mm",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                o.split("Plate 150 x 150 x 10 mm. " + text + ".")

    def test_report(self):
        result = json.loads((o.ROOT / "results/gen5/ops5.json").read_text())
        self.assertEqual(
            hashlib.sha256(o.WEIGHTS.read_bytes()).hexdigest(), result["weights_sha256"]
        )
        train = {tuple(row["words"]) for row in data.training()}
        for group, record in zip(data.evaluation(), result["rows"], strict=True):
            for row, score in zip(group, record["operations"], strict=True):
                self.assertNotIn(tuple(row["words"]), train)
                self.assertEqual(row["text"], score["text"])
                if score["exact"]:
                    kind, payload, _ = o.decode(row["text"])
                    self.assertEqual((kind, payload), (score["kind"], score["expected"]))
                elif "error" in score:
                    with self.assertRaises(ValueError):
                        o.decode(row["text"])
            self.assertEqual(record["exact"], record["nominal"] and record["edited"])
