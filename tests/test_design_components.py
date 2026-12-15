"""Integrity checks for the independent Gen-68 synthetic requests."""

from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS
from formacad.eval.design_components import omitted_fields, records


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, default=lambda p: p.to_dict())
    return sha256(raw.encode()).hexdigest()


def _quantities(text):
    """Independently recover the multiset of unsigned quantities in mm or degrees."""
    amounts = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*(cm|mm)?", text.lower())
    return Counter(Decimal(value) * (10 if unit == "cm" else 1) for value, unit in amounts)


def _expected(row, skip=None):
    """Convert the reference numbers into the measurement basis of the request."""
    target = row["target"]
    values = {k: abs(Decimal(str(v))) for k, v in target.values.items() if k != skip}
    if "clearance" in values:
        is_radial = "radial" in row["text"].lower()
        if target.ops[0] == "planter" and not is_radial:
            values["clearance"] *= 2
        if target.ops[0] != "planter" and is_radial:
            values["clearance"] /= 2
    return Counter(values.values())


class ComponentChallenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()
        cls.key = omitted_fields()

    def test_frozen_records_and_answer_key(self):
        self.assertEqual(
            _digest(self.rows), "783259a436ac6197770e3413cdb8cddaca8550ad5d02d4deb6444b5b5c8d7401"
        )
        self.assertEqual(
            _digest(self.key), "35a7681abf743196ca6607be8e2b515da9679cd387da615cd2928944ffcc8ea5"
        )
        self.assertEqual(records(), self.rows)
        self.assertEqual(omitted_fields(), self.key)
        self.assertEqual(len(self.rows), 384)
        self.assertEqual(len({r["text"].lower() for r in self.rows}), 384)
        self.assertEqual(len({_digest(r["target"]) for r in self.rows[::2]}), 192)
        for row in self.rows:
            self.assertEqual(set(row), {"text", "target", "family", "style", "pair", "issue"})
            tokens = re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+|[^\s]", row["text"])
            self.assertLessEqual(len(tokens), 128)

    def test_all_programs_in_every_style(self):
        complete = self.rows[::2]
        for style in range(6):
            subset = [row for row in complete if row["style"] == style]
            self.assertEqual({row["target"].ops for row in subset}, set(ASSEMBLY_PROGRAMS))
            self.assertEqual(
                Counter(row["family"] for row in subset), dict(plate=8, shaft=8, planter=8, ring=8)
            )
        for row in complete:
            self.assertEqual(row["target"].ops[0], row["family"])
            self.assertEqual(row["issue"], "complete")
            self.assertEqual(_quantities(row["text"]), _expected(row))

    def test_exact_omissions_and_other_negatives(self):
        negative = self.rows[1::2]
        self.assertEqual(
            Counter(row["issue"] for row in negative),
            dict(missing=72, conflict=48, unsupported=48, basis=18, direction=6),
        )
        self.assertEqual(set(self.key), {r["pair"] for r in negative if r["issue"] == "missing"})
        for pair, row in enumerate(negative):
            source = self.rows[2 * pair]
            self.assertIsNone(row["target"])
            self.assertEqual(row["pair"], pair)
            for key in ("style", "pair", "family"):
                self.assertEqual(row[key], source[key])
            if row["issue"] == "missing":
                field = self.key[pair]
                self.assertIn(field, source["target"].values)
                self.assertEqual(_quantities(row["text"]), _expected(source, field))
            else:
                self.assertTrue(row["text"].startswith(source["text"]))
                words = set(re.findall("[a-z]+", row["text"].lower()))
                if row["issue"] == "direction":
                    self.assertTrue({"clockwise", "counterclockwise"} <= words)
                if row["issue"] == "basis":
                    self.assertTrue({"radial", "diametral"} <= words)

    def test_handedness_and_fit_basis(self):
        turns, fits = Counter(), Counter()
        for row in self.rows[::2]:
            values = row["target"].values
            words = set(re.findall("[a-z]+", row["text"].lower()))
            if "twist" in values:
                expected = "clockwise" if values["twist"] < 0 else "counterclockwise"
                self.assertEqual(words & {"clockwise", "counterclockwise"}, {expected})
                turns[expected] += 1
            if "clearance" in values:
                basis = words & {"radial", "diametral"}
                self.assertEqual(len(basis), 1)
                fits[row["family"], basis.pop()] += 1
        self.assertEqual(turns, dict(clockwise=12, counterclockwise=12))
        for basis in ("radial", "diametral"):
            for family, count in (("ring", 24), ("shaft", 24), ("planter", 12)):
                self.assertEqual(fits[family, basis], count)
