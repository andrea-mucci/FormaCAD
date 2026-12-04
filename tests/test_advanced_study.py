from pathlib import Path
import json
import runpy
import tempfile
import unittest
from unittest.mock import Mock
from xml.etree import ElementTree
import re

study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/advanced-study.py"))


class AdvancedStudyTests(unittest.TestCase):
    def test_offline_form(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "study.html"
            study["render"](path)
            page = path.read_text()
        self.assertEqual(page.count("<textarea "), 5)
        diagrams = re.findall(r"<svg .*?</svg>", page)
        self.assertEqual(len(diagrams), 11)
        for svg in diagrams:
            ElementTree.fromstring(svg)
        for term in ('"parameters"', "fetch(", "placeholder=", "localStorage"):
            self.assertNotIn(term, page)
        for term in (
            "consent_local_evaluation",
            "human_authored",
            "advanced-",
            "After edit",
            "linked to A",
        ):
            self.assertIn(term, page)

    def test_consent_and_refusal(self):
        targets = study["tasks"]()
        answer = dict(
            author_id="fixture",
            id="floor",
            prompt="fixture only",
            human_authored=False,
            consent_local_evaluation=False,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "invalid.jsonl"
            path.write_text(json.dumps(answer))
            with self.assertRaises(ValueError):
                list(study["validate"]([path], targets))
        parser = Mock()
        parser.inspect.side_effect = ValueError("private wording")
        result = study["assess"](parser, targets, answer)
        self.assertTrue(result["refused"])
        self.assertFalse(result["nominal"])
        self.assertNotIn("private wording", str(result))

    def test_units_and_renamed_edits(self):
        for key, target in study["tasks"]().items():
            pred = json.loads(json.dumps(target))
            pred["edits"] = []
            name = next(iter(target["edits"][0]))
            pred["parameters"]["changed"] = pred["parameters"].pop(name)
            for f in pred["features"]:
                for field in f:
                    if f[field] == name:
                        f[field] = "changed"
            result = study["compare"](target, pred)
            self.assertTrue(all(result["states"]), key)
        target = study["tasks"]()["slope"]
        mixed = json.loads(json.dumps(target))
        f = mixed["features"][0]
        f["angle"], f["diameter"] = f["diameter"], f["angle"]
        with self.assertRaisesRegex(ValueError, "units"):
            study["compare"](target, mixed)

    def test_matching_nominal_can_fail_edit(self):
        target = study["tasks"]()["passage"]
        # Negate the seed X coordinate and compare a symmetric pair. The initial
        # shape agrees, but changing width exposes an incorrect center anchor.
        target["parameters"]["x"] = target["parameters"]["width"] / 4
        target["features"][0]["mirror"] = "x"
        pred = json.loads(json.dumps(target))
        pred["features"][0]["x_from"] = "center"
        result = study["compare"](target, pred)
        self.assertTrue(result["nominal"])
        self.assertFalse(result["edited"])
