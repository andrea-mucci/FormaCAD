"""Verify label reconstruction and frozen attachment and mirror contrasts."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest

from cadbench import frame, general
from cadbench.design import compare_shapes
from cadbench.frame_data import CHILDREN, COUNTS, TITLES, data
from cadbench.unified_geometry import compile_graph, oracle

OUT = Path(__file__).resolve().parents[1] / "results/frame"


class FrameDataTests(unittest.TestCase):
    def test_generated_labels_and_holdout(self):
        counts, parents = Counter(), Counter()
        ids, templates = set(), set()
        for row in data():
            split = row["split"]
            counts[split] += 1
            self.assertNotIn(row["id"], ids)
            ids.add(row["id"])
            template = re.sub(r"[+-]?\d+(?:\.\d+)? (?:mm|cm|degrees)", "@", row["prompt"].lower())
            self.assertNotIn(template, templates)
            templates.add(template)
            request = row["request"]
            features = request["features"]
            self.assertTrue(any(f["kind"] in (*CHILDREN, "compound") for f in features))
            self.assertEqual(len(frame.labels(row)), len(features) + 1)
            for i, (text, f) in enumerate(
                zip(row["prompt"].split(". "), [dict(kind="plate"), *features], strict=True)
            ):
                self.assertEqual(text.startswith(TITLES[f["kind"]][-1]), split == "frames")
                if f["kind"] in CHILDREN:
                    self.assertTrue(1 <= f["parent"] < i)
                    parent = features[f["parent"] - 1]
                    self.assertEqual(parent["kind"], "boss")
                    self.assertIn(parent["x"], {k for e in request["edits"] for k in e})
                    parents[split, f["parent"]] += 1
                elif f["kind"] == "compound":
                    self.assertLess(
                        row["bindings"].index(f["angle"]), row["bindings"].index(f["tilt"])
                    )
                    for axis in ("angle", "tilt"):
                        self.assertIn(f[axis], {k for e in request["edits"] for k in e})
            if split == "frames":
                compile_graph(request)
        self.assertEqual(counts, COUNTS)
        for split in COUNTS:
            for parent in range(1, 5):
                self.assertGreater(parents[split, parent], 0)

    def frozen(self, split, digest):
        path = OUT / (split + ".jsonl")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(len(rows), 16)
        for i, r in enumerate(rows):
            self.assertEqual(r["id"], f"{split}{i:04}")
            self.assertEqual(r["split"], split)
            frame.labels(r)
            compile_graph(r["request"])
        return rows

    def test_independent(self):
        rows = self.frozen(
            "independent", "d473f8a8eaa9d6346c36ce821e1e08e1bfa7391c40133163470a39ed042de327"
        )
        self.assertEqual(sum(len(r["request"]["edits"]) for r in rows), 61)
        for r in rows:
            self.assertTrue(
                any(f["kind"] in (*CHILDREN, "compound") for f in r["request"]["features"])
            )

    def test_reflections(self):
        rows = self.frozen(
            "reflections", "eae7d3491256c19dc5b11a69be246ace0dbb75fa6201f1d6aaf03b0dabd1559e"
        )
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            general.labels(a)
            general.labels(b)
            left, right = a["request"], b["request"]
            self.assertNotEqual(left["features"][0]["mirror"], right["features"][0]["mirror"])
            expected = dict(
                left, features=[dict(left["features"][0], mirror=right["features"][0]["mirror"])]
            )
            self.assertEqual(expected, right)
            self.assertEqual(compare_shapes(oracle(left, {}), oracle(right, {}))["status"], "fail")
