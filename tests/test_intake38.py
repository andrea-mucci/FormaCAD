from hashlib import sha1
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import intake32, intake38 as m
from tests.test_intake32 import blob, review, tetra


class TopologyLabels(unittest.TestCase):
    def test_counts(self):
        a = np.ones((7, 8, 9), bool)
        self.assertEqual(m.betti(a), [1, 0, 0])
        a[1, 1, 1] = False
        a[4, 4] = False
        a[5, 6] = False
        self.assertEqual(m.betti(a), [1, 2, 1])
        self.assertEqual(m.betti(a.T), [1, 2, 1])
        self.assertEqual(m.betti(np.zeros_like(a)), [0, 0, 0])
        with self.assertRaises(ValueError):
            m.betti(a.astype(float))

    def test_diagonals(self):
        a = np.zeros((3,) * 3, bool)
        a[0, 0, 0] = a[1, 1, 1] = True
        self.assertEqual(m.betti(a), [2, 0, 0])
        self.assertEqual(m.betti(~a), [1, 0, 0])

    def test_geometry(self):
        tri = m.read_mesh(tetra([1, 2, 3]), ".stl")
        fp = m.targets(tri)[0]["normalized_sha256"]
        result = m.labels(tri, fp)
        self.assertEqual(result["source"], [1, 0, 0])
        self.assertTrue(all(v["counts_match"] for v in result["grids"].values()))
        with self.assertRaisesRegex(ValueError, "changed geometry"):
            m.labels(tri, "0" * 64)

    def test_mixed_repository(self):
        raw, license_text, scope = tetra([1, 2, 3]), b"fixture", b"fixture data only"
        row = review(raw, "training") | dict(
            asset=blob("example.stl", raw),
            license_entry=blob("LICENSE-CCBYSA40", license_text),
            data_license_checked=True,
            scope_sha256=m.o.digest(scope),
        )
        policy = dict(
            publishers={"prusa3d": "training"}, licenses={m.o.digest(license_text): "CC BY-SA 4.0"}
        )

        def parse(r):
            return intake32.metadata(
                json.dumps(r).encode(), raw, license_text, "training", policy=policy
            )

        self.assertEqual(parse(row)["rights"]["license"], "CC BY-SA 4.0")
        with self.assertRaises(ValueError):
            parse(row | dict(data_license_checked=False))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            d = p / row["repo"]
            d.mkdir(parents=True)
            (d / "README.md").write_bytes(scope)
            entries = [row["license_entry"], blob("README.md", scope), row["asset"]]
            tree = b"".join(
                b"100644 " + e["path"].encode() + b"\0" + bytes.fromhex(e["sha"]) for e in entries
            )
            rev = sha1(f"tree {len(tree)}\0".encode() + tree).hexdigest()
            m.o.write(d / "tree.json", dict(tree=entries, truncated=False))
            m.o.write(
                d / "commit.json",
                dict(
                    sha=row["revision"],
                    commit=dict(tree=dict(sha=rev)),
                    html_url=f"https://github.com/{row['repo']}/commit/{row['revision']}",
                ),
            )
            reviews = p / "reviews"
            reviews.mkdir()
            m.o.write(reviews / "part.json", row)
            intake32.audit(reviews, p)
            (d / "README.md").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                intake32.audit(reviews, p)
