from collections import Counter
import unittest

from cadbench.design import compare_shapes
from cadbench.hybrid import patch
from cadbench.hybrid_data import normalize, samples
from cadbench.hybrid_geometry import oracle
from cadbench.language_data import augment


class LanguageDataTests(unittest.TestCase):
    def test_every_eligible_source_round_trips(self):
        counts = Counter()
        changed = 0
        for row in samples():
            if row["split"] not in ("train", "validation"):
                continue
            result = augment(row, 73)
            counts[result["split"]] += 1
            order = result["permutation"]
            changed += order != sorted(order)
            self.assertEqual(result["split"], row["split"])
            self.assertFalse(result["training_approved"])
            self.assertEqual(sorted(order), list(range(len(row["values"]))))
            self.assertEqual(
                normalize(result["prompt"]), (result["text"], [row["values"][i] for i in order])
            )
            restored = [
                f"@{order[int(t[1:])]}" if t.startswith("@") else t for t in result["tokens"]
            ]
            self.assertEqual(restored, row["tokens"])
            change = patch(result["edit_request"], result["values"])
            self.assertEqual(result["edits"], [change])
            self.assertEqual(
                {f"p{order[int(k[1:])]}": v for k, v in change.items()}, row["edits"][0]
            )
        self.assertEqual(counts, {"train": 1568, "validation": 216})
        self.assertGreater(changed, 1000)

    def test_rejects_other_splits_and_inconsistent_edits(self):
        row = next(r for r in samples() if r["split"] == "train")
        for split in ("challenge", "dimensions", "wording", "test", "unknown"):
            with self.assertRaises(ValueError):
                augment(dict(row, split=split), 0)
        with self.assertRaises(ValueError):
            augment(dict(row, edits=[]), 0)

    def test_shared_and_equal_independent_slots_survive_edit(self):
        row = dict(
            id="probe",
            split="train",
            values=[96, 80, 10, 5, 5],
            tokens="plate @0 @1 @2 bore @3 xholes @4 corners @3".split(),
            edit_request="Set @3 to 6 mm",
            edits=[{"p3": 6}],
        )
        variants = [augment(row, k) for k in range(20)]
        self.assertEqual(variants, [augment(row, k) for k in range(20)])
        self.assertGreater(len({r["text"] for r in variants}), 10)
        result = next(r for r in variants if r["permutation"].index(3) != 3)
        self.assertIn("center feature", result["prompt"])

        def shape(item, edited):
            edit = item["edits"][0] if edited else {}
            values = [edit.get(f"p{i}", v) for i, v in enumerate(item["values"])]
            return oracle(item["tokens"], values)

        for edited in (False, True):
            self.assertTrue(compare_shapes(shape(row, edited), shape(result, edited))["ok"])
