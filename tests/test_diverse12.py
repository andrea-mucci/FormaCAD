import json
from collections import Counter
from random import Random
import unittest

from cadbench import diverse12 as d, model12_data, scaling12


class Diversity(unittest.TestCase):
    def test_rewording_preserves_targets(self):
        r = Random(77)
        for _ in range(6):
            row = model12_data.render(r)
            for fresh in (False, True):
                other = d.describe(row["request"], r, fresh=fresh)
                self.assertEqual(row["request"], other["request"])
                self.assertNotEqual(row["text"], other["text"])

    def test_report(self):
        result = json.loads((d.PRIMARY.parent / "diverse.json").read_text())
        self.assertEqual(result["primary_sha256"], scaling12.digest(d.PRIMARY))
        self.assertEqual(result["weights"][d.WEIGHTS.name], scaling12.digest(d.WEIGHTS))
        self.assertEqual(len(result["rows"]), 379)
        for k, t in result["totals"].items():
            rows = [r for r in result["rows"] if r["suite"] == k]
            self.assertEqual(len(rows), t["n"])
            for name in ("small", "large", "diverse"):
                self.assertEqual(Counter(r["scores"][name] for r in rows), t[name])
        fresh = [r for r in result["rows"] if r["suite"] == "fresh"]
        for task, row in zip(d.fresh_tasks(), fresh, strict=True):
            self.assertEqual((task["text"], task["request"]), (row["text"], row["request"]))
            self.assertEqual(
                scaling12.evaluate(task, d.model12, d.WEIGHTS, True), row["scores"]["diverse"]
            )
