import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cadbench import benchmark23, intake29 as t


def tetra(span):
    v = np.vstack((np.zeros(3), np.diag(span)))
    return t.intake24.binary(v[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]])


def review(raw, role="evaluation_only"):
    return dict(
        approved=True,
        rights_checked=True,
        role=role,
        family="toy",
        aliases=["other name"],
        retrieved_utc="2025-01-01T00:00:00Z",
        file={"ID": "2", "Thing ID": "1", "License": t.LICENSE},
        project={"Thing ID": "1", "License": t.LICENSE, "Author": "example", "Name": "sample"},
        download=f"{t.source.DATASET}/resolve/{t.source.REVISION}/raw_meshes/2.stl",
        revision=t.source.REVISION,
        lfs=dict(oid=t.o.digest(raw), size=len(raw)),
    )


class Intake(unittest.TestCase):
    def test_permissions(self):
        r = review(b"test", "training")
        row = t.metadata(r, "training")
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["rights"]["weight_release"], "deny")
        self.assertTrue(row["rights"]["share_alike"])
        for patch in [
            dict(approved=False),
            dict(rights_checked=1),
            dict(role="evaluation_only"),
            dict(download=r["download"] + "?changed"),
            dict(aliases="invalid"),
            dict(file={**r["file"], "License": "unknown"}),
        ]:
            with self.assertRaises(ValueError):
                t.metadata(r | patch, "training")

    def test_exclusions(self):
        raw = tetra([1, 2, 3])
        row = t.metadata(review(raw), "evaluation_only")
        with self.assertRaisesRegex(ValueError, "identity"):
            t.admit({("credit", "othername")}, [], t.describe(row, raw))
        sig = []
        t.admit(set(), sig, t.describe(row, raw))
        with self.assertRaisesRegex(ValueError, "similar"):
            t.admit(set(), sig, t.describe(row, tetra([2, 4, 6])))

    def test_private_release(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            prior = tetra([1, 1, 1])
            row = t.metadata(review(prior), "evaluation_only")
            row.update(
                asset_id="prior",
                project_id="prior",
                family_id="prior",
                creator_id="prior",
                creator_credit="someone",
                source="prior",
                evidence={},
            )
            (p / "mesh").mkdir()
            (p / row["path"]).write_bytes(prior)
            (p / "inventory.jsonl").write_text(json.dumps(row) + "\n")
            t.o.build(p / "inventory.jsonl", p / "bounded")
            root = p / "in"
            root.mkdir()
            raw = tetra([1, 2, 6])
            t.o.write(root / "2.json", review(raw))
            (root / "2.stl").write_bytes(prior)
            args = (root, "evaluation_only", [p / "bounded"], p / "out")
            with self.assertRaisesRegex(ValueError, "changed source"):
                t.freeze(*args)
            self.assertFalse((p / "out").exists())
            (root / "2.stl").write_bytes(raw)
            self.assertEqual(t.freeze(*args), 1)
            result = benchmark23.release(p / "out")[0][0]
            self.assertEqual(
                result["evidence"]["review_sha256"],
                t.o.digest((p / "out/reviews/2.json").read_bytes()),
            )
            verify = (p / "out", "evaluation_only", [p / "bounded"])
            self.assertEqual(t.verify(*verify), 1)
            (p / "out/reviews/2.json").write_bytes((p / "out/reviews/2.json").read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "changed provenance"):
                t.verify(*verify)
            with self.assertRaisesRegex(ValueError, "fresh"):
                t.freeze(*args)
