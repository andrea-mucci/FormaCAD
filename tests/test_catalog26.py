import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from cadbench import catalog26 as c, organic16_demo as demo


def sample(raw):
    return dict(
        approved=True,
        rights_checked=True,
        license_url=c.intake24.CC0,
        license_text="CC0 1.0",
        source="https://www.printables.com" + "/model/1-sample",
        creator="Fixture",
        aliases=["Second name"],
        title="Example",
        credit="Fixture",
        family="sample",
        role="training",
        retrieved_utc="2026-01-01T00:00:00Z",
        file="example.obj",
        member="example.obj",
        sha256=c.o.digest(raw),
        member_sha256=c.o.digest(raw),
    )


RAW = b"v 0 0 0\nv 1 0 0\nv 0 2 0\nv 0 0 3\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"


class Catalog(unittest.TestCase):
    def test_review_and_archive(self):
        review = sample(RAW)
        for change in (
            dict(approved=False),
            dict(license_text="unspecified"),
            dict(source=review["source"] + "?token=x"),
            dict(member_sha256="f" * 64),
        ):
            with self.assertRaises(ValueError):
                c.record(dict(review, **change), RAW)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("example.obj", RAW)
            z.writestr("ignored.txt", b"ignore")
        raw = buf.getvalue()
        review.update(file="example.zip", sha256=c.o.digest(raw))
        row, _, _ = c.record(review, raw)
        self.assertIn(("credit", "secondname"), c.aliases(row))
        with self.assertRaises(ValueError):
            c.record(dict(review, member="../example.obj"), raw)

    def test_private_replay_and_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.obj").write_bytes(RAW)
            prior = demo.fixture(root, "old", demo.pod(5) * [1, 1, 0.1])
            demo.manifest(root, [prior])
            d = root / "bounded"
            c.o.build(root / "inventory.jsonl", d)
            r = sample(RAW)
            out = root / "training"
            with self.assertRaises(ValueError):
                c.prepare(root, [dict(r, role="evaluation_only")], [d], out)
            self.assertEqual(c.prepare(root, [r], [d], out)["accepted"], 1)
            self.assertEqual(c.load(out, [d])[1].shape, (1, 8, 2))
            with self.assertRaises(ValueError):
                c.evaluate_only(
                    root, dict(r, role="evaluation_only"), [out / "release/bounded"], root / "test"
                )
            next((out / "release/original").glob("*/download")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.load(out, [d])

    def test_similarity_requires_individual_review_and_geometric_evidence(self):
        row = dict(asset_id="web26-sample", evidence={})
        a = dict(normalized_sha256="old", area_mm2=10.0, volume_mm3=1.0)
        b = dict(a, volume_mm3=4.0)
        x = np.ones(38)
        self.assertTrue(c.conflicts(row, b, x, [a], [x]))
        row["evidence"]["reviewed_distinct"] = {"old": "different cavity"}
        self.assertTrue(c.conflicts(row, a, x, [a], [x]))
        self.assertFalse(c.conflicts(row, b, x, [a], [x]))
        self.assertTrue(c.conflicts(row, b, x, [a, dict(a, normalized_sha256="other")], [x, x]))

    def test_step_external_reference(self):
        with self.assertRaises(ValueError):
            c.step(b"ISO-10303-21; REFERENCE")
