import json
from pathlib import Path
from random import Random
import unittest

from cadbench import model12, model13 as reader, model12_data, scaling12, scaling13


PROMPT = (
    "For this plate I need 160 across, 74 front to back, 10 thick, all in mm. "
    "Please include a hole, x needs to be -55, y 2, diameter 10. "
    "Window x -20 y 4 length 18 width 12. "
    "Pocket x 20 y opposite of the second diameter 16 depth 4. "
    "Boss x 55 y linked to feature 3 diameter 15 height 5."
)


class NormalizedReader(unittest.TestCase):
    def test_predict_and_replay_original_evidence(self):
        p = reader.predict(PROMPT)
        self.assertEqual(reader.replay(p), p["request"])
        self.assertEqual(p["route"], "model13")
        self.assertEqual(p["request"]["relations"]["f3_y"], dict(source="f2_y", scale=-1, offset=0))
        evidence = p["trace"]["evidence"]
        for key, kind, expected in [
            ("width", "value", "160"),
            ("depth", "unit", "mm"),
            ("f1_x", "value", "-55"),
            ("f3_y", "link", "opposite of the second"),
            ("f4_y", "link", "linked to feature 3"),
        ]:
            self.assertEqual(PROMPT[slice(*evidence[key][kind])], expected)

    def test_stock_and_feature_across_differ(self):
        words = [t.word for t in reader.scan("Plate 80 across. Hole 10 mm across.")]
        self.assertIn("wide", words)
        self.assertEqual(words[-2], "across")

    def test_deferred_annotation_survives_normalization(self):
        r = Random(1303)
        for _ in range(5):
            row = model12_data.render(r, style="deferred")
            self.assertEqual(reader.validate_labels(row), row["spans"])

    def test_refusals(self):
        for old, new in [
            ("10 thick", "thick"),
            ("a hole", "no hole"),
            ("a hole", "a rectangular hole"),
            ("y 2", "x 2"),
            ("all in mm", "all in mm cm"),
            ("linked to feature 3", "linked to feature 4"),
            ("front to back", "wide"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                reader.predict(PROMPT.replace(old, new))

    def test_normalization_keeps_unit_assignments(self):
        text = "Default is mm. Plate 18 cm by 7 cm by 10 mm."
        raw = model12.scan(text)
        normalized = reader.scan(text)
        self.assertEqual(reader.bindings(raw), reader.bindings(normalized))
        # Removing 'of' would attach cm directly to the 5 and override mm.
        with self.assertRaisesRegex(ValueError, "units apply"):
            reader.scan("Default mm. Plate 5 of cm.")

    def test_wrong_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "Gen-13"):
            reader.predict(PROMPT, model12.SMALL)

    def test_combined_report_uses_same_inputs_and_checks_edits(self):
        folder = Path(__file__).resolve().parents[1] / "results/gen13"
        report = json.loads((folder / "language_combined.json").read_text())
        prompts = []
        for name in ("language.json", "language_free.json"):
            path = folder / name
            self.assertEqual(scaling12.digest(path), report["source"][name])
            prompts.extend(
                (r["suite"], r["text"])
                for r in json.loads(path.read_text())["rows"]
                if "previous_index" not in r
            )
        self.assertCountEqual(prompts, [(r["suite"], r["text"]) for r in report["rows"]])
        for row in report["rows"]:
            for version in ("gen12", "gen13"):
                score = row[version]
                if score["outcome"] == "verified":
                    self.assertEqual(score["request"], row["request"])
                    self.assertTrue(score["nominal"] and score["edited"] and score["route"])

    def test_report_matches_checkpoint_and_pairs(self):
        report = json.loads(
            (Path(__file__).resolve().parents[1] / "results/gen13/language.json").read_text()
        )
        self.assertEqual(report["weights"][reader.WEIGHTS.name], scaling12.digest(reader.WEIGHTS))
        self.assertEqual(len(report["edits"]), 60)
        rows = report["rows"]
        pairs = [
            {r["pair"]: r["request"] for r in rows if r["suite"] == suite}
            for suite in ("new_prefix", "new_reordered")
        ]
        self.assertEqual(pairs[0], pairs[1])
        self.assertEqual(set(pairs[0]), set(report["edits"]))
        self.assertEqual(report["totals"]["controls"]["gen13"], {"refused": 60})
        for reader_name in scaling13.READERS:
            self.assertTrue(
                all(
                    sum(group[reader_name].values()) == group["n"]
                    for group in report["totals"].values()
                )
            )
