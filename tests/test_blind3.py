"""Validate challenge inputs, independent edit probes and rejection accounting."""

from collections import Counter
from copy import deepcopy
import unittest

from cadbench import blind3 as b


class Challenge(unittest.TestCase):
    def test_frozen_pairs(self):
        rows = b.inputs()
        self.assertEqual(len(set(r["prompt"] for r in rows)), 40)
        self.assertEqual(
            Counter(r["group"] for r in rows),
            dict(control=8, joined=8, conversational=8, mixed=8, negative=8),
        )
        for i in range(8):
            variants = [r for r in rows if r["layout"] == i]
            self.assertTrue(all(r["target"] == variants[0]["target"] for r in variants[:4]))
            self.assertIsNone(variants[-1]["target"])
            self.assertTrue(variants[-1]["reason"])

    def test_nominal_match_is_insufficient(self):
        target = b.inputs()[0]["target"]
        refs, _ = b.references(0, target)
        proposal = dict(
            request=deepcopy(target), bindings=[dict(parameter=k) for k in b.names(target)]
        )
        link = proposal["request"]["relations"]["f3_x"]
        link["terms"].reverse()
        self.assertTrue(b.assess(target, refs, proposal)["all_states"])
        # Same starting X, but the hole follows the sum with a constant offset.
        link["offset"] = 6
        for t in link["terms"]:
            t["scale"] = 1
        s = b.assess(target, refs, proposal)
        self.assertTrue(s["nominal"])
        self.assertFalse(s["all_states"])
        self.assertFalse(any(c["ok"] for c in s["states"][1:]))

    def test_negative_counts_returned_errors(self):
        predictions = dict(
            gen2=dict(error="rejected"), strict=dict(request={}), hybrid=dict(error="rejected")
        )
        scores = {k: b.assess(None, [], v) for k, v in predictions.items()}
        report = b.summarize([dict(group="negative", predictions=predictions, scores=scores)])[
            "negative"
        ]
        self.assertEqual(report["strict"]["wrong"], 1)
        self.assertEqual(report["strict"]["pass"], 0)
        self.assertEqual(report["hybrid"]["pass"], 1)
        self.assertEqual(report["gen2"]["wrong"], 0)
