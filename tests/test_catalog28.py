import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import catalog28 as c, organic16_demo as demo
from tests.test_intake25 import glb, review


def candidate(raw):
    r = review(raw)
    for k in ("derived_sha256", "retrieved_utc"):
        r.pop(k)
    return dict(r, role="training", rights_checked=True, size_bytes=len(raw))


class ScanIntake(unittest.TestCase):
    def test_training_tie_break_never_waives_holdout(self):
        a = dict(held_out=False, compactness=10.0, genus=0, normals=np.zeros(19))
        self.assertIsNone(c.distinction(a, a))
        for update in (dict(compactness=20.0), dict(genus=3), dict(normals=np.ones(19))):
            b = dict(a, **update)
            self.assertIsNotNone(c.distinction(a, b))
            self.assertIsNone(c.distinction(dict(a, held_out=True), b))
            self.assertIsNone(c.distinction(a, dict(b, held_out=True)))

    def test_small_debris_only(self):
        t = c.intake25.triangles(glb())
        for other in (t, t + 10000):
            with self.assertRaises(ValueError):
                c.scan28.shell(np.concatenate([t, other]))
        result, stats = c.scan28.shell(np.concatenate([t, t * 0.001 + 10000]))
        self.assertEqual(len(result), len(t))
        self.assertEqual(stats["components"], 2)
        self.assertLess(stats["discarded_area_fraction"], 0.005)

    def test_rights_before_download(self):
        r = candidate(glb())
        for change in (
            dict(rights_checked=False),
            dict(approved=False),
            dict(role="test"),
            dict(mesh_url="https://example.org/file.glb"),
            dict(size_bytes=0),
        ):
            with self.assertRaises(ValueError):
                c.authorize(dict(r, **change))
        r["record"]["content"]["descriptiveNonRepeating"]["online_media"]["media"][0]["usage"][
            "access"
        ] = "unknown"
        with self.assertRaises(ValueError):
            c.authorize(r)

    def test_resume_screen_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = glb()
            r = candidate(raw)
            (p / (r["package_id"] + ".glb")).write_bytes(raw)
            stage = p / "stage"

            def run(v):
                return c.attempt((p, stage, json.dumps(v), False))["status"]

            self.assertEqual(run(r), "staged")
            self.assertEqual(run(r), "resumed")
            self.assertEqual(run(dict(r, sha256="1" * 64)), "rejected")
            self.assertEqual(run(dict(r, catalog_revision="b" * 40)), "rejected")
            fixture = demo.fixture(p, "old", demo.pod(5) * [1, 1, 0.1])
            demo.manifest(p, [fixture])
            old = p / "old"
            c.o.build(p / "inventory.jsonl", old)
            out = p / "batch"
            self.assertEqual(c.build(stage, [old], out), dict(accepted=1, excluded=0))
            self.assertEqual(c.load(out, [old])[0].shape, (1, 2, 2, 8, 18))
            release = out / "release"
            row = next(iter(c.o.inventory(release / "inventory.jsonl").values()))
            prefix = "original/" + row["asset_id"] + "/"
            c.verify(release, prefix, row, c.o.asset(release, row, c.o.LIMIT), replay=True)
            with self.assertRaisesRegex(ValueError, "no eligible"):
                c.build(stage, [release / "bounded"], p / "repeat")
            (release / prefix / "source.glb").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.load(out, [old])
            next(stage.glob("si-*/observations.npz")).write_bytes(b"changed")
            self.assertEqual(run(r), "rejected")
