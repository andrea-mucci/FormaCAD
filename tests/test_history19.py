import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import cadquery as cq
import torch

from cadbench import history19 as h

DEMO = Path(__file__).resolve().parents[1] / "results/hybrid/demo"
SOURCE = DEMO / "part.FCStd"


class History(unittest.TestCase):
    def test_native_nominal_and_edit(self):
        recipe, ops = h.extract(SOURCE)
        for edits, name in [({}, "part.step"), ({"Dimensions.Param_p3": 6}, "edit-0.step")]:
            actual, used = h.replay(h.dimensions(recipe, edits), ops)
            expected = cq.importers.importStep(str(DEMO / name)).val()
            self.assertEqual(used, ops)
            self.assertLess(
                actual.cut(expected).Volume() + expected.cut(actual).Volume(),
                1e-6 * expected.Volume(),
            )

    def test_reject_stale_native(self):
        with zipfile.ZipFile(SOURCE) as z:
            raw = z.read("Document.xml")
        for obj, key, attribute, value in [
            ("Feature", "Placement", "Px", "34"),
            ("Feature", "Placement", "Q3", "0"),
            ("Feature001", "Radius", "value", "1.0"),
            ("Feature001", "Angle", "value", "180"),
            ("Feature002", "Tool", "value", "Missing"),
        ]:
            with self.subTest(key=key, attribute=attribute), tempfile.TemporaryDirectory() as tmp:
                root = ET.fromstring(raw)
                p = root.find(
                    f"./ObjectData/Object[@name='{obj}']/Properties/Property[@name='{key}']"
                )
                p[0].set(attribute, value)
                path = Path(tmp) / "changed.FCStd"
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr("Document.xml", ET.tostring(root))
                with self.assertRaises(ValueError):
                    h.extract(path)

    def test_bounded_formula_and_edits(self):
        r, _ = h.extract(SOURCE)
        for edits in (
            {"Dimensions.NotAParameter": 1},
            {"Dimensions.Param_p3": float("nan")},
            {"Dimensions.Param_p3": -1},
        ):
            with self.assertRaises(ValueError):
                h.dimensions(r, edits)
        r["primitives"][0]["expressions"]["Length"] = "open('unsafe')"
        with self.assertRaises(ValueError):
            h.dimensions(r)

    def test_repair_only_after_invalid_geometry(self):
        stock = ("box", 0, 0, 0, 10, 10, 5)
        inside = ("cylinder", 5, 5, 1, 1, 2)
        with self.assertRaises(ValueError):
            h.replay([stock, inside], ["fuse"])
        _, ops = h.replay([stock, inside], ["fuse"], repair=True)
        self.assertEqual(ops, ["cut"])
        crossing = ("cylinder", 5, 5, 4, 1, 2)
        for label in ("cut", "fuse"):
            _, used = h.replay([stock, crossing], [label], repair=True)
            self.assertEqual(used, [label])
        with self.assertRaises(ValueError):
            h.replay([stock, ("box", 20, 20, 20, 1, 1, 1)], ["cut"], repair=True)

    def test_masked_cli_freezes_nominal_choices(self):
        r, ops = h.extract(SOURCE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema="formacad.history19.v1", model=h.Predictor().state_dict()), path)
            out = Path(tmp) / "result"
            args = [
                "history19",
                str(SOURCE),
                "--weights",
                str(path),
                "--repair",
                "--set",
                "Dimensions.Param_p3=6",
                "--output",
                str(out),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(h, "predict", return_value=ops) as predict,
            ):
                h.main()
            self.assertEqual(predict.call_count, 1)
            self.assertEqual(predict.call_args.args[1], h.dimensions(r))
            record = json.loads((out / "history.json").read_text())
            self.assertTrue(record["step_reopened"] and record["review_required"])
            self.assertEqual(record["used"], ops)

    def test_attention_padding(self):
        model = h.Predictor().eval()
        rows = h.dimensions(h.extract(SOURCE)[0])
        x = h.features(rows)[None]
        mask = torch.zeros(x.shape[:2], dtype=torch.bool)
        extra = torch.ones((1, 1), dtype=torch.bool)
        with torch.no_grad():
            y = model(x, mask)
            padded = model(torch.cat([x, 100 * x[:, :1]], 1), torch.cat([mask, extra], 1))
        torch.testing.assert_close(y, padded[:, :-1])
