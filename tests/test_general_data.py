from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest

from cadbench.general import labels
from cadbench.general_data import COUNTS, NEW, NAMES, SIZES, data
from cadbench.unified_geometry import compile_graph

ROOT = Path(__file__).resolve().parents[1]


class GeneralDataTests(unittest.TestCase):
    def test_generated_supervision_and_split_boundaries(self):
        counts = Counter()
        ids = set()
        masked = set()
        pairs = Counter()
        edits = set()
        for row in data():
            split = row["split"]
            counts[split] += 1
            self.assertNotIn(row["id"], ids)
            ids.add(row["id"])
            prompt = row["prompt"]
            key = re.sub(r"[+-]?\d+(?:\.\d+)? (?:mm|cm|degrees)", "@", prompt.lower())
            self.assertNotIn(key, masked)
            masked.add(key)
            req = row["request"]
            kinds = [f["kind"] for f in req["features"]]
            self.assertTrue(set(NEW).intersection(kinds))
            examples = labels(row)
            self.assertEqual(len(examples), len(kinds) + 1)
            for kind, clause in zip(["plate", *kinds], re.split(r"\. ", prompt), strict=True):
                self.assertEqual(clause.startswith(NAMES[kind][-1]), split == "advanced")
            if split == "advanced":
                pairs[tuple(sorted(set(NEW).intersection(kinds)))] += 1
                self.assertEqual(len(req["edits"]), 4)
                for patch in req["edits"]:
                    ((key, value),) = patch.items()
                    self.assertNotEqual(value, req["parameters"][key])
                    edits.add(key.split("_")[-1])
        self.assertEqual(counts, COUNTS)
        self.assertEqual(set(pairs.values()), {12})
        self.assertEqual(len(pairs), 4)
        self.assertEqual(edits, {"width", "angle", "x", "height", "bore", "recess"})

    def test_frozen_ai_cases(self):
        path = ROOT / "results/general/fresh.jsonl"
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "cfdf9e6e0631f7a102c202d664c98bfe042006660a2bc755712b3c72da61448c",
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(len(rows), 16)
        seen = set()
        for i, row in enumerate(rows):
            self.assertEqual(row["id"], f"fresh{i:04}")
            self.assertEqual(row["split"], "fresh")
            labels(row)
            compile_graph(row["request"])
            seen.update(f["kind"] for f in row["request"]["features"])
        self.assertTrue(set(NEW) <= seen <= set(SIZES))
