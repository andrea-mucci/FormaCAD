import copy
import json
from pathlib import Path
import re
import runpy
import tempfile
import unittest
from unittest.mock import Mock
from xml.etree import ElementTree

study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/frame-study.py"))


class FrameStudyTests(unittest.TestCase):
    def test_form(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "page.html"
            study["render"](path)
            text = path.read_text()
        self.assertEqual(text.count("<textarea "), 4)
        diagrams = re.findall(r"<svg .*?</svg>", text)
        self.assertEqual(len(diagrams), 8)
        for svg in diagrams:
            ElementTree.fromstring(svg)
        for s in (
            "consent_local_evaluation",
            "human_authored",
            "frames-",
            "After one edit",
            "Attached to feature",
        ):
            self.assertIn(s, text)
        for s in ('"parameters"', "fetch(", "localStorage", "placeholder="):
            self.assertNotIn(s, text)

    def test_missing_consent(self):
        answer = dict(
            id="rotation",
            author_id="fixture",
            prompt="unit test",
            human_authored=True,
            consent_local_evaluation=False,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private.jsonl"
            path.write_text(json.dumps(answer))
            with self.assertRaises(ValueError):
                study["score"]([path], Path(d) / "scores")

    def test_paired_denominator_and_renamed_axes(self):
        targets = study["tasks"]()
        models = dict(cnn=Mock(), transformer=Mock())
        models["cnn"].inspect.side_effect = ValueError("private detail")

        def proposal(key):
            r = copy.deepcopy(targets[key])
            r["edits"] = []
            if "ay" in r["parameters"]:
                r["parameters"]["spin"] = r["parameters"].pop("ay")
                r["features"][0]["tilt"] = "spin"
            return dict(request=r, questions=["Review"])

        models["transformer"].inspect.side_effect = proposal
        answers = [dict(author_id="fixture", id=k, prompt=k) for k in targets]
        summary, private = study["compare"](answers, targets, models)
        self.assertEqual(summary["cnn"]["refused"], 4)
        self.assertEqual(summary["transformer"]["clarification"], 4)
        self.assertEqual(summary["transformer_only"], 4)
        self.assertEqual(summary["cnn_only"], 0)
        self.assertNotIn("private detail", str(private))
        self.assertNotIn("fixture", str(summary))
        for rec in private:
            self.assertTrue(all(rec["transformer"]["states"]))

    def test_correct_nominal_wrong_edit(self):
        r = study["tasks"]()["reflected"]
        r["parameters"]["x"] = r["parameters"]["width"] / 4
        pred = copy.deepcopy(r)
        pred["features"][0]["x_from"] = "center"
        # Negate a named reference instead so independent source values still align.
        pred["features"][0]["x"] = "-x"
        pred["edits"] = []
        refs = [study["oracle"](r, e) for e in [{}, *r["edits"]]]
        model = Mock()
        model.inspect.return_value = dict(request=pred)
        result = study["assess"](model, dict(prompt="fixture"), r, refs)
        self.assertTrue(result["nominal"])
        self.assertFalse(result["all_states"])
