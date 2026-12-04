"""Gen-10 dimensions, checkpoint compatibility and controlled comparison."""

from decimal import Decimal
import json
from pathlib import Path
from random import Random
import unittest

from cadbench import example9, model9, model9_train, model10 as m, scaling10


class Dimensions(unittest.TestCase):
    def test_both_checkpoints_replay(self):
        for path, layers, width in [(model9.WEIGHTS, 1, 64), (m.WEIGHTS, 2, 96)]:
            net, _ = m.load(path)
            self.assertEqual((len(net.encoder.layers), net.embed.embedding_dim), (layers, width))
            candidate = m.predict(example9.PART, path)
            self.assertEqual(candidate["route"], "model10")
            self.assertEqual(m.replay(candidate), example9.target())
            self.assertEqual(candidate["request"], example9.target())
            for pointer in candidate["trace"]["pointers"].values():
                self.assertIn(pointer["raw_role"], model9.TAGS)
                self.assertAlmostEqual(sum(pointer["owners"]), 1, places=4)

    def test_mixed_default_and_evidence(self):
        for value, unit, expected in [("1.2", "cm", 12), ("0.5", "inches", 12.7)]:
            text = "Dimensions in mm. " + example9.PART.replace("12 mm", value + " " + unit)
            candidate = m.predict(text)
            self.assertEqual(candidate["request"]["parameters"]["f1_diameter"], expected)
            trace = candidate["trace"]["evidence"]
            for k, want in (("value", value), ("unit", unit)):
                self.assertEqual(text[slice(*trace["f1_diameter"][k])], want)
            self.assertEqual(text[slice(*trace["f1_y"]["unit"])], "mm")

    def test_preposition(self):
        text = (
            "Plate 140 x 72 x 10 mm. Add a hole at (-30, 0). Add a boss at (30, 0). "
            "Set the hole diameter to 9. Make the boss 15 in diameter and 5 high."
        )
        for path in (model9.WEIGHTS, m.WEIGHTS):
            candidate = m.predict(text, path)
            self.assertEqual(candidate["request"]["parameters"]["f2_diameter"], 15)
            self.assertIn(m.PREPOSITION, candidate["warnings"])
            span = candidate["trace"]["evidence"]["f2_diameter"]["unit"]
            self.assertEqual(text[slice(*span)], "mm")
        self.assertEqual(scaling10.measurements("1in diameter and 4 mm"), [Decimal("25.4"), 4])
        self.assertEqual(scaling10.measurements("X 1 in diameter 4 mm"), [Decimal("25.4"), 4])

    def test_unit_ambiguity(self):
        for text in (
            "Plate 10 mm. Hole 1 in diameter.",
            "Dimensions in cm. Units mm. Hole 4.",
            "Plate 10 mm. Hole 2 cm X 3.",
            "Dimensions in mm. Hole 3 ft.",
            "Dimensions in mm. Hole 1 in diameter. X 3.",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                m.units(m.scan(text))

    def test_conflicting_references_and_extra_numbers(self):
        for prompt in (
            example9.PART.replace("diameter to the hole", "diameter to feature 3"),
            example9.PART + " Add 2 mm.",
            example9.PART.replace("opposite of", "twice"),
        ):
            with self.assertRaises(ValueError):
                m.predict(prompt)

    def test_unit_variants(self):
        rng = Random(704)
        for _ in range(12):
            row = model9_train.render(rng)
            changed = scaling10.metric_variant(row)
            self.assertIn(" cm", changed["text"])
            self.assertEqual(changed["request"], row["request"])
            self.assertEqual(
                scaling10.measurements(changed["text"]), scaling10.measurements(row["text"])
            )
            with self.assertRaises(ValueError):
                model9.units(model9.scan(changed["text"]))

    def test_comparison(self):
        report = json.loads(
            (Path(__file__).resolve().parents[1] / "results/gen10/scaling.json").read_text()
        )
        for path in (model9.WEIGHTS, m.WEIGHTS):
            expected = report["checkpoints"][path.name]
            self.assertEqual(expected["sha256"], scaling10.BASE.digest(path))
            self.assertEqual(
                expected["parameters"], sum(p.numel() for p in m.load(path)[0].parameters())
            )
        valid = [
            r
            for r in scaling10.wording9.inputs()
            if r["request"] is not None and r["suite"].startswith("new_")
        ]
        self.assertEqual(scaling10.evaluate(valid), report["gen9_development"])
        for key in ("wording", "synthetic", "unit_variant", "unit_original"):
            group = report[key]
            for counts in [*group["scores"].values(), *group["small_to_large"].values()]:
                self.assertEqual(sum(counts.values()), group["n"])
