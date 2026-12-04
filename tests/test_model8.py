"""Conversational span prediction and exact measurement handling."""

import unittest
from copy import deepcopy

from cadbench import model8 as m, model8_train as train


class SpanReader(unittest.TestCase):
    prompt = "Plate 132 x 76 x 9 mm. A 9 diameter hole at (-31,7). A 17 by 11 window at (22,-3)."

    def test_unlabelled_copy_and_replay(self):
        text = self.prompt.replace("-31", "−30.25")
        candidate = m.predict(text)
        self.assertEqual(candidate["route"], "model8")
        req = m.replay(candidate)
        self.assertEqual(req, candidate["request"])
        self.assertEqual(
            req["parameters"],
            dict(
                width=132,
                depth=76,
                thickness=9,
                f1_x=-30.25,
                f1_y=7,
                f1_diameter=9,
                f2_x=22,
                f2_y=-3,
                f2_length=17,
                f2_width=11,
            ),
        )
        evidence = candidate["trace"]["evidence"]["f1_x"]
        self.assertEqual(text[slice(*evidence["value"])], "−30.25")
        self.assertEqual(text[slice(*evidence["unit"])], "mm")

    def test_unit_scope(self):
        tokens = m.scan("12×8×1 centimeters. 1 inch. −.5 mm")
        self.assertEqual(
            [tokens[j].word for _, j in sorted(m.units(tokens).items())],
            ["cm", "cm", "cm", "in", "mm"],
        )
        for text in ["1 cm 2 mm 3", "1 ft and 2 mm", "1 mm cm", "1 2 3"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                m.units(m.scan(text))

    def test_refusals(self):
        for suffix in [
            " Do not drill.",
            " Add a chamfer.",
            " feature 1",
            " and 12 mm",
            " Plus a boss.",
            " Use feet.",
        ]:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                m.predict(self.prompt + suffix)

    def test_unsupported_mutations(self):
        from cadbench.example8 import PART

        self.assertEqual(m.predict(PART)["request"]["relations"]["f2_y"]["scale"], 1)
        for text in [
            PART.replace("same as", "twice"),
            PART.replace("same as", "independent of"),
            PART.replace("through hole", "square through hole"),
            PART + " Round all corners.",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                m.predict(text)

        # Even an unfamiliar link anchor predicted as a negative reference
        # needs explicit evidence of sign inversion.
        with self.assertRaises(ValueError):
            m.check_links(
                m.scan("follows feature 1"),
                ["y", "outside", "outside"],
                ["plate", "hole", "boss"],
                [dict(owner=2, field="y", link="opposite1")],
                dict(f2_y=dict(link=[0, 7])),
            )

    def test_generated_alignment(self):
        row = next(train.public_rows())
        words, labels = m.encode_row(row)
        self.assertEqual(len(words), len(labels))
        self.assertEqual(
            sum(label[1] >= 0 for label in labels),
            len(row["request"]["parameters"]) + len(row["request"].get("relations", {})),
        )
        bad = deepcopy(row)
        bad["spans"]["f1"] = bad["spans"]["plate"]
        with self.assertRaises(ValueError):
            m.encode_row(bad)

    def test_link_evidence_and_source_veto(self):
        from cadbench.affine import expand_parameters

        text = (
            "Plate 132 x 76 x 9 mm. A 9 diameter hole at (-31,7). "
            "Hole x opposite of feature 1 y same as feature 1 diameter linked to feature 1."
        )
        candidate = m.predict(text)
        span = candidate["trace"]["evidence"]["f2_x"]["link"]
        self.assertEqual(text[slice(*span)], "opposite of feature 1")
        p = expand_parameters(m.replay(candidate), dict(f1_x=-28, f1_y=2, f1_diameter=7))
        self.assertEqual((p["f2_x"], p["f2_y"], p["f2_diameter"]), (28, 2, 7))

        tokens = m.scan("same as feature 2")
        arg = dict(owner=3, field="y", link="same1")
        ev = dict(f3_y=dict(link=[0, 4]))
        with self.assertRaises(ValueError):
            m.check_links(
                tokens,
                ["y", "outside", "outside", "outside"],
                ["plate", "hole", "boss", "hole"],
                [arg],
                ev,
            )
