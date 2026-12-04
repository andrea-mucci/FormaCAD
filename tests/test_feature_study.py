import json
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
study = runpy.run_path(str(ROOT / "scripts/feature-study.py"))


class StudyTests(unittest.TestCase):
    def test_cards_and_privacy(self):
        with tempfile.TemporaryDirectory() as d:
            page = Path(d) / "index.html"
            study["render"](page)
            html = page.read_text()
            self.assertEqual(html.count("<textarea "), 8)
            for word in ('"parameters"', '"prompt":', '"bindings"', "fetch("):
                self.assertNotIn(word, html)
            self.assertIn("linked to preceding hole", html)

    def test_consent_duplicates_and_invalid_id(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test"
            r = dict(
                author_id="fixture",
                id="relative1",
                prompt="synthetic fixture",
                human_authored=True,
                consent_local_evaluation=True,
            )
            targets = study["tasks"]()
            for changes in [
                dict(human_authored=False),
                dict(consent_local_evaluation=False),
                dict(id="unknown"),
                dict(author_id=""),
            ]:
                path.write_text(json.dumps(r | changes))
                with self.assertRaises(ValueError):
                    list(study["validate"]([path], targets))
            path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                list(study["validate"]([path, path], targets))

    def test_paired_state_and_linked_renaming(self):
        tasks = study["tasks"]()
        kind, target = tasks["seat2"]
        pred = json.loads(json.dumps(target))
        key = next(iter(target["edits"][0]))
        pred["parameters"]["renamed"] = pred["parameters"].pop(key)
        for hole in pred["holes"]:
            for k, v in hole.items():
                if v == key:
                    hole[k] = "renamed"
        self.assertEqual(study["compare"](kind, target, pred), dict(nominal=True, edited=True))
        pred["parameters"]["renamed"] += 1
        with self.assertRaises(ValueError):
            study["compare"](kind, target, pred)
        kind, target = tasks["relative1"]
        bad = dict(target, pattern=dict(target["pattern"], mirror="none"))
        self.assertFalse(study["compare"](kind, target, bad)["nominal"])

    def test_shared_model_uses_original_reference(self):
        kind, target = study["tasks"]()["relative1"]
        pred = dict(
            parameters=target["parameters"],
            features=[dict(kind="hole", x="x", y="y", diameter="diameter", **target["pattern"])],
        )
        self.assertEqual(study["compare"](kind, target, pred), dict(nominal=True, edited=True))
