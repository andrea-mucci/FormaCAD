import json
from pathlib import Path
import unittest

from cadbench import synthetic_parts as synth
from cadbench.design import compare_shapes

ROOT = Path(__file__).resolve().parents[1]


class ExpandedSyntheticTests(unittest.TestCase):
    def test_original_pilot_is_an_exact_prefix(self):
        previous = [
            json.loads(line)
            for line in (ROOT / "results/phase1-community/synthetic-pairs.jsonl")
            .read_text()
            .splitlines()
        ]
        original = list(synth.samples(12, 73, original=True))
        self.assertEqual(original, list(synth.samples(12, 73))[:60])
        self.assertEqual(len(previous), 3 * len(original))
        for i, (family, p, edits) in enumerate(original):
            for j, patch in enumerate([{}, *edits]):
                row = previous[3 * i + j]
                self.assertEqual(row["id"], f"{family}-{i}-{j}")
                self.assertEqual(row["split"], synth.SPLIT[family])
                self.assertEqual(row["completion"], synth.program(family, p | patch))
                self.assertTrue(row["prompt"].startswith(synth.prompt(family, p)))

    def test_unique_targets_and_whole_family_splits(self):
        self.assertEqual(synth.SPLIT.keys(), synth.BODY.keys())
        self.assertEqual(set(synth.SPLIT.values()), {"train", "validation", "test"})
        self.assertTrue(all(synth.SPLIT[k] == v for k, v in synth.ORIGINAL.items()))
        targets = {
            synth.program(kind, p | edit)
            for kind, p, edits in synth.samples(12, 73)
            for edit in [{}, *edits]
        }
        self.assertEqual(len(targets), 360)
        for invalid in [0, 501]:
            with self.assertRaises(ValueError):
                list(synth.samples(invalid, 73))

    def test_new_templates_in_cadquery_at_extreme_dimensions(self):
        # Smallest permitted stock and largest edited secondary dimension.
        for kind in synth.SPLIT.keys() - synth.ORIGINAL.keys():
            with self.subTest(family=kind):
                params = dict(w=38, h=12, m=6.5)
                if kind in ("rounded", "arch", "tray"):
                    params["d"] = 32
                reference, _ = synth.oracle(kind, params)
                namespace = {}
                exec(synth.program(kind, params), namespace)
                (result,) = namespace["result"].vals()
                self.assertTrue(compare_shapes(reference, result)["ok"])

    def test_pedestal_keeps_two_tapers_in_every_state(self):
        # A single straight cone has no change in slope at the middle profile.
        cases = [r for r in synth.samples(500, 73) if r[0] == "pedestal"]
        self.assertEqual(len(cases), 500)
        for _, p, edits in cases:
            for patch in [{}, *edits]:
                q = p | patch
                self.assertNotEqual(q["w"], 8 * q["m"])
        family, p, _ = list(synth.samples(12, 73))[103]
        self.assertEqual((family, p), ("pedestal", dict(w=42, h=18, m=5)))
