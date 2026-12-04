from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import itertools
import json
from pathlib import Path
import re
import unittest

from cadbench.unified_data import data


MENTION = re.compile(
    r"(-?\d+(?:\.\d+)?) (mm|cm)\b|\b(same|shared|reuse|match|matching|linked|repeat)\b"
)


class UnifiedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(data())

    def test_frozen_challenge(self):
        from cadbench.unified import labels
        from cadbench.unified_geometry import compile_graph

        path = Path(__file__).resolve().parents[1] / "results/unified/challenge.jsonl"
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "9b7f0f5f05784d384ff33f7363d6318d91fabaf3f4a8ac927bf2a5a1edee7b49",
        )
        challenge = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(challenge), 16)
        self.assertEqual(len({row["id"] for row in challenge}), 16)
        prompts = {r["prompt"] for r in self.rows}
        for row in challenge:
            self.assertEqual(row["split"], "challenge")
            self.assertNotIn(row["prompt"], prompts)
            labels(row)
            compile_graph(row["request"])

    def test_reproducible_splits(self):
        self.assertTrue(all(a == b for a, b in zip(self.rows, data(), strict=True)))
        self.assertEqual(
            Counter(r["split"] for r in self.rows),
            dict(train=5000, validation=300, test=60, wording=60),
        )
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        families = defaultdict(set)
        designs = set()
        templates = set()
        for row in self.rows:
            request = row["request"]
            family = tuple(sorted(f["kind"] for f in request["features"]))
            families[row["split"]].add(family)
            designs.add(json.dumps([request["features"], request["parameters"]], sort_keys=True))
            templates.add(MENTION.sub(lambda m: m[3] or "@", row["prompt"].lower()))
            self.assertEqual(
                row["prompt"].startswith("Use a rectangular plate"), row["split"] == "wording"
            )
        self.assertEqual(len(designs), len(self.rows))
        self.assertEqual(len(templates), len(self.rows))
        self.assertEqual(len(families["test"]), 12)
        self.assertFalse(families["test"] & (families["train"] | families["validation"]))
        self.assertTrue(families["wording"] <= families["train"])

    def test_every_mention_and_edit(self):
        for row in self.rows:
            req = row["request"]
            p = req["parameters"]
            clauses = row["prompt"].rstrip(".").split(". ")
            self.assertEqual(len(clauses), len(req["features"]) + 1)
            labels = iter(zip(row["roles"], row["bindings"], strict=True))
            known = set()
            reused = set()
            previous = {}
            stock = {k: k for k in ("width", "depth", "thickness")}
            for i, (clause, feature) in enumerate(
                zip(clauses, [stock, *req["features"]], strict=True)
            ):
                self.assertEqual(
                    "90 degrees" in clause,
                    feature.get("kind") == "countersink" and "recess" not in feature,
                )
                remaining = set(feature) - {"kind", "mirror", "x_from", "y_from"}
                for m in MENTION.finditer(clause):
                    role, name = next(labels)
                    remaining.remove(role)
                    self.assertEqual(feature[role], name)
                    if m[3]:
                        self.assertIn(name, known)
                        self.assertEqual(previous[role], name)
                        reused.add(name)
                    else:
                        self.assertEqual(name, f"f{i}_{role}" if i else role)
                        self.assertNotIn(name, known)
                        self.assertEqual(Decimal(m[1]) * (10 if m[2] == "cm" else 1), p[name])
                        known.add(name)
                self.assertFalse(remaining)
                previous = feature
            self.assertIsNone(next(labels, None))
            self.assertEqual(known, set(p))
            self.assertEqual(req["edits"][0], {"width": p["width"] + 6})
            self.assertEqual(len(req["edits"]), 1 + bool(reused))
            if reused:
                [(name, value)] = req["edits"][1].items()
                self.assertIn(name, reused)
                self.assertGreater(value, p[name])

    def test_envelopes_after_edits(self):
        # Conservative square footprints bound every operation, including rounded slots.
        for row in self.rows:
            req = row["request"]
            for patch in [{}, *req["edits"]]:
                p = req["parameters"] | patch
                occupied = []
                for f in req["features"]:
                    if "mouth" in f:
                        self.assertGreater(p[f["mouth"]], p[f["diameter"]])
                    if "recess" in f:
                        self.assertLess(p[f["recess"]], p["thickness"])
                    if "length" in f:
                        self.assertGreater(p[f["length"]], p[f["width"]])
                    radius = (
                        max(p[f[k]] for k in ("mouth", "diameter", "length", "side") if k in f) / 2
                    )
                    coords = []
                    for axis, span, start in [("x", "width", "left"), ("y", "depth", "bottom")]:
                        v = p[f[axis]]
                        half = p[span] / 2
                        edge = f[axis + "_from"]
                        c = v if edge == "center" else (v - half if edge == start else half - v)
                        self.assertLess(abs(c) + radius, half)
                        coords.append((c, -c) if f["mirror"] in (axis, "both") else (c,))
                    for x, y in itertools.product(*coords):
                        for a, b, r in occupied:
                            self.assertGreater(max(abs(a - x), abs(b - y)), r + radius)
                        occupied.append((x, y, radius))
