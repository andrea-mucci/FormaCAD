"""Portable transfer checks. Upstream originals are only needed for the CLI."""

import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import cadquery as cq

from cadbench import transfer2


class Transfer(unittest.TestCase):
    def test_pins_and_edits(self):
        pins = json.loads(Path(transfer2.__file__).with_name("transfer2_sources.json").read_text())
        rows = list(transfer2.cases())
        self.assertCountEqual(pins, [r["name"] for r in rows])
        self.assertEqual([r["scope"] for r in rows].count("plate"), 6)
        self.assertTrue(all(len(r["edits"]) == 2 for r in rows))
        self.assertEqual(rows[0]["edits"][0]["value"], 4)
        self.assertIn("radius 2 mm", next(r["prompt"] for r in rows if r["scope"] != "plate"))

    def test_measurement_edits_and_same_frame(self):
        row = next(r for r in transfer2.cases() if r["name"].startswith("Ex002"))
        feature = dict(
            kind="hole",
            x="px",
            y="py",
            diameter="d",
            x_from="center",
            y_from="center",
            mirror="none",
        )
        request = dict(
            parameters=dict(width=80, depth=60, thickness=10, px=0, py=0, d=22), features=[feature]
        )
        model = Mock()
        binding = dict(parameter="width")
        model.inspect.return_value = dict(request=request, bindings=[binding], questions=[])
        refs = [
            transfer2.centered(
                cq.Workplane("XY")
                .box(w, 60, 10)
                .faces(">Z")
                .workplane()
                .hole(22)
                .val()
                .translate((12, 35, -8))
            )
            for w in (80, 100, 120)
        ]
        self.assertTrue(transfer2.score(model, row, refs)["ok"])
        binding["parameter"] = "depth"
        wrong = transfer2.score(model, row, refs)
        self.assertTrue(wrong["nominal"])
        self.assertEqual(wrong["edits"], 0)
        self.assertFalse(wrong["ok"])
        refs[0] = refs[0].translate((1, 0, 0))
        self.assertFalse(transfer2.score(model, row, refs)["nominal"])
        model.inspect.side_effect = ValueError("unsupported")
        rejected = transfer2.score(model, row, refs)
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["edits"], 0)
