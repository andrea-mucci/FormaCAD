"""Integrity checks for the independent component-pair panel."""

from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_FIELDS, ASSEMBLY_PROGRAMS, Program
from formacad.eval import design_pairs


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _figures(text):
    return Counter(Decimal(x) for x in _NUMBER.findall(text))


class TestDesignPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = design_pairs.records()
        cls.complete = cls.rows[::2]
        cls.missing = design_pairs.omitted_fields()
        cls.twins = design_pairs.swaps()

    def test_frozen_release(self):
        serialized = json.dumps(
            [self.rows, self.twins, self.missing], default=Program.to_dict, sort_keys=True
        )
        self.assertEqual(
            sha256(serialized.encode()).hexdigest(),
            "dcb39c619fdca2f552b2c4763325b484f2dc9881fca12976e2876f7139c0ce12",
        )
        self.assertEqual(len({r["text"] for r in self.rows}), 384)
        self.assertEqual(len({repr(r["target"]) for r in self.complete}), 192)
        self.assertEqual({r["target"].ops for r in self.complete}, set(ASSEMBLY_PROGRAMS))
        self.assertEqual(
            Counter(r["family"] for r in self.complete),
            {"shaft": 96, "planter": 48, "ring": 24, "plate": 24},
        )
        self.assertEqual({r["style"] for r in self.rows}, set(range(6)))

    def test_swaps_only_exchange_required_values(self):
        participants = [i for pair in self.twins for i in pair]
        self.assertEqual(
            sorted(participants),
            [i for i, r in enumerate(self.complete) if r["family"] in {"shaft", "planter"}],
        )
        self.assertEqual(len(self.twins), 72)
        for i, j in self.twins:
            a, b = self.complete[i], self.complete[j]
            self.assertEqual(a["target"].ops, b["target"].ops)
            key = "shell" if a["family"] == "shaft" else "floor"
            v = dict(a["target"].values)
            self.assertNotEqual(v[key], v["wall"])
            v["wall"], v[key] = v[key], v["wall"]
            self.assertEqual(v, b["target"].values)
            self.assertEqual(_NUMBER.sub("#", a["text"]), _NUMBER.sub("#", b["text"]))
            self.assertEqual(_figures(a["text"]), _figures(b["text"]))
            self.assertEqual(
                sum(
                    x != y
                    for x, y in zip(
                        _NUMBER.findall(a["text"]), _NUMBER.findall(b["text"]), strict=True
                    )
                ),
                2,
            )

    def test_drawings(self):
        from formacad.kernel.design import validate

        for row in self.complete:
            validate(row["target"])

    def test_complete_and_negative_quantities(self):
        issues, conventions, directions = Counter(), Counter(), Counter()
        self.assertEqual(set(self.missing.values()), set(ASSEMBLY_FIELDS))
        for i, row in enumerate(self.complete):
            target = row["target"]
            negative = self.rows[2 * i + 1]
            self.assertIsNone(negative["target"])
            self.assertEqual(row["pair"], i)
            for key in ("pair", "style", "family"):
                self.assertEqual(row[key], negative[key])
            family, text = row["family"], row["text"]
            amounts = {k: abs(Decimal(str(v))) for k, v in target.values.items()}
            if "clearance" in amounts:
                radial = "radial clearance" in text
                self.assertNotEqual(radial, "diametral clearance" in text)
                conventions[family, radial] += 1
                if radial and family != "planter":
                    amounts["clearance"] /= 2
                if not radial and family == "planter":
                    amounts["clearance"] *= 2
            if "twist" in amounts:
                clockwise = target.values["twist"] < 0
                directions[clockwise] += 1
                self.assertIn(" clockwise" if clockwise else " counterclockwise", text)
            self.assertEqual(_figures(text), Counter(amounts.values()))
            issue = negative["issue"]
            issues[issue] += 1
            figures = _figures(negative["text"])
            self.assertEqual(i in self.missing, issue == "omission")
            if issue == "omission":
                figures[amounts[self.missing[i]]] += 1
                self.assertEqual(figures, _figures(text))
            elif issue == "unsupported":
                self.assertTrue(negative["text"].startswith(text))
                self.assertEqual(figures, _figures(text))
            else:
                self.assertTrue(negative["text"].startswith(text))
                self.assertEqual(figures.total(), len(amounts) + 1)
        self.assertEqual(issues, {"omission": 64, "unsupported": 64, "conflict": 64})
        self.assertEqual(directions, {True: 12, False: 12})
        for family, count in (("shaft", 48), ("planter", 12), ("ring", 12)):
            for radial in (True, False):
                self.assertEqual(conventions[family, radial], count)
