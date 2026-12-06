import unittest
from cadbench.pairs33 import eligible, identities


class PairIsolation(unittest.TestCase):
    def test_reject_protected_or_unapproved(self):
        row = dict(
            status="reviewed",
            split="train",
            intended_use="training",
            rights=dict(local_training="allow"),
            creator_id="author",
            project_id="project",
            creator_credit="Artist",
            source="example",
            sha256="bytes",
        )
        eligible(row, "mesh", set())
        for tag in identities(row, "mesh"):
            with self.assertRaises(ValueError):
                eligible(row, "mesh", {tag})
        for change in (
            dict(status="pending"),
            dict(split="test"),
            dict(intended_use="evaluation_only"),
            dict(rights={}),
        ):
            with self.assertRaises(ValueError):
                eligible(dict(row, **change), "mesh", set())

    def test_private_pair_separates_targets_and_rejects_overlap(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        from cadbench import intake32, pairs33
        from tests.test_intake32 import review, tetra

        with (
            TemporaryDirectory() as tmp,
            patch.dict(intake32.LICENSES, {intake32.o.digest(b"fixture"): "test-only"}),
        ):
            root = Path(tmp)
            train, test = root / "train", root / "test"
            for path, role, span in [(train, "training", 3), (test, "evaluation_only", 4)]:
                raw = tetra([1, 2, span])
                evidence = review(raw, role)
                evidence["aliases"] = []
                row = intake32.metadata(json.dumps(evidence).encode(), raw, b"fixture", role)
                (path / "mesh").mkdir(parents=True)
                (path / row["path"]).write_bytes(raw)
                (path / "inventory.jsonl").write_text(json.dumps(row) + "\n")
                intake32.o.build(path / "inventory.jsonl", path / "bounded")
            folder = root / "out"
            self.assertEqual(pairs33.run(train, [test], folder)["pairs"], 1)
            pair = folder / "pair-00000"
            with np.load(pair / "input.npz", allow_pickle=False) as src:
                self.assertEqual(src["mask"].shape, (3, 64, 64))
                self.assertNotIn("sections", src)
            with np.load(pair / "views.npz", allow_pickle=False) as src:
                self.assertEqual(src["mask"].shape, (2, 3, 64, 64))
            for a, b in [(train, train), (test, train)]:
                with self.assertRaises(ValueError):
                    pairs33.run(a, [b], root / "bad")
                self.assertFalse((root / "bad").exists())
