"""Frozen contrast pairs, including equal solids with different edit behaviour."""

import hashlib
import json
from pathlib import Path
import unittest
from cadbench.general import labels
from cadbench.unified_geometry import compile_graph, oracle
from cadbench.design import compare_shapes

PATH = Path(__file__).resolve().parents[1] / "results/general/blind.jsonl"


class BlindPairs(unittest.TestCase):
    def test_frozen_labels_and_graphs(self):
        self.assertEqual(
            hashlib.sha256(PATH.read_bytes()).hexdigest(),
            "59c08da1b753a64bbab453032a879dff1e43c700346e6feffe8467f27b9008cb",
        )
        rows = list(map(json.loads, PATH.read_text().splitlines()))
        self.assertEqual(len(rows), 20)
        for i, r in enumerate(rows):
            self.assertEqual(r["id"], f"blind{i:04}")
            self.assertEqual(r["split"], "blind")
            self.assertEqual(len(r["request"]["edits"]), 2)
            labels(r)
            compile_graph(r["request"])

    def test_contrasts_have_distinguishable_targets(self):
        rows = list(map(json.loads, PATH.read_text().splitlines()))
        for i in range(10):
            with self.subTest(pair=i):
                a, b = (r["request"] for r in rows[2 * i : 2 * i + 2])
                self.assertEqual(a["edits"], b["edits"])
                same = i in (4, 5, 6, 8)
                baseline = compare_shapes(oracle(a, {}), oracle(b, {}))
                self.assertEqual(baseline["status"], "pass" if same else "fail")
                if same:
                    patch = a["edits"][0]
                    edited = compare_shapes(oracle(a, patch), oracle(b, patch))
                    self.assertEqual(edited["status"], "fail")
