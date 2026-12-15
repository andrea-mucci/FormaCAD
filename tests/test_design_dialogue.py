"""Integrity checks for the independent, frozen generation 67 challenge."""

from collections import Counter
import hashlib
import json
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS
from formacad.eval.design_dialogue import cases
from formacad.kernel.design import validate


_NUMBER = re.compile(r"([0-9]+(?:\.[0-9]+)?) *(mm|cm)?")


class TestDesignDialogue(unittest.TestCase):
    def test_frozen_records(self):
        rows = [
            (c.text, c.target.to_dict() if c.target else None, c.group, c.family) for c in cases()
        ]
        payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "0db18e89771bd030e9efface3456321b0d7cb6a1ec4f12b840a1a192148514a0",
        )

    def test_paired_coverage(self):
        panel = cases()
        self.assertEqual(len(set(c.text for c in panel)), 384)
        self.assertEqual(
            Counter(c.group for c in panel),
            dict(
                complete=192,
                missing=48,
                unsupported=54,
                units=24,
                conflict=24,
                negation=24,
                fit=12,
                direction=6,
            ),
        )
        self.assertEqual(
            Counter(c.family for c in panel[::2]), dict(plate=48, ring=48, planter=48, shaft=48)
        )
        self.assertEqual({c.target.ops for c in panel[::2]}, set(ASSEMBLY_PROGRAMS))
        for good, bad in zip(panel[::2], panel[1::2], strict=True):
            self.assertEqual(good.family, bad.family)
            self.assertEqual(good.group, "complete")
            self.assertIsNotNone(good.target)
            self.assertIsNone(bad.target)
            self.assertEqual(good.target.ops[0], good.family)
            validate(good.target)
            if good.family == "shaft":
                self.assertGreater(good.target.values["diameter"], 42)
            delta = {"missing": -1, "conflict": 1}.get(bad.group, 0)
            if bad.group != "unsupported":
                self.assertEqual(len(_NUMBER.findall(bad.text)), len(good.target.values) + delta)
            if bad.group == "fit":
                self.assertIn("diametral interference", bad.text)
            if bad.group == "direction":
                self.assertIn("spiral", good.target.ops)
                self.assertEqual(
                    set(re.findall(r"\b\w*clockwise\b", bad.text)),
                    {"clockwise", "counterclockwise"},
                )

    def test_surface_values_and_lengths(self):
        for c in cases():
            self.assertNotRegex(c.text, r"[{}\[\]]")
            self.assertLess(len(re.findall(r"[a-zA-Z]+|\S", c.text)), 180)
            self.assertLessEqual(len(_NUMBER.findall(c.text)), 12)
            if c.target is None:
                continue
            observed = sorted(
                round(float(number) * (10 if unit == "cm" else 1), 6)
                for number, unit in _NUMBER.findall(c.text)
            )
            self.assertEqual(observed, sorted(abs(x) for x in c.target.values.values()), c.text)
            if "spiral" in c.target.ops:
                direction = "clockwise" if c.target.values["twist"] < 0 else "counterclockwise"
                self.assertEqual(re.findall(r"\b\w*clockwise\b", c.text), [direction])
