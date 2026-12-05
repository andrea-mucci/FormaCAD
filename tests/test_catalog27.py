import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import catalog27 as c, catalog27_mesh as geometry, organic16_demo as demo
from tests.test_catalog26 import RAW, sample


class BulkCatalog(unittest.TestCase):
    def test_closed_oriented_single_shell(self):
        tri = geometry.read(RAW, ".obj")
        self.assertEqual(geometry.inspect(tri)[2]["euler"], 2)
        flipped = tri.copy()
        flipped[0] = flipped[0, ::-1]
        geometry.inspect(flipped, orient_input=True)
        np.testing.assert_array_equal(flipped, tri)
        for invalid in (
            tri[:-1],
            np.r_[tri, tri + 10],
            np.r_[tri, tri],
            tri[:, ::-1],
            np.r_[tri, -tri[:, ::-1]],
        ):
            with self.assertRaises(ValueError):
                geometry.inspect(invalid)

    def test_reduction_with_invariant_checks(self):
        raw = c.intake24.binary(demo.pod(4, rings=60, sides=96))
        derived, stats = geometry.convert(raw, ".stl")
        self.assertLess(len(derived), len(raw))
        self.assertTrue(geometry.close(stats["before"], stats["after"]))
        self.assertFalse(geometry.close(stats["before"], dict(stats["after"], euler=0)))

    def test_quadric_fallback_still_requires_closed_surface(self):
        raw = c.intake24.binary(demo.pod(4, rings=140, sides=96))
        with patch.object(
            geometry, "simplify", return_value=geometry.read(RAW, ".obj")[:-1]
        ) as bad:
            with self.assertRaises(ValueError):
                geometry.convert(raw, ".stl")
        self.assertTrue(bad.call_args.kwargs["quadric"])

    def test_stream_rejection_freeze_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.obj").write_bytes(RAW)
            priors = [demo.fixture(root, "old", demo.pod(5) * [1, 1, 0.1])]
            demo.manifest(root, priors)
            old = root / "old"
            c.o.build(root / "inventory.jsonl", old)
            stage = root / "stage"
            review = sample(RAW)
            rows = [
                dict(review, approved=False),
                dict(review, role="evaluation_only"),
                dict(review, sha256="bad"),
                review,
            ]
            report = c.stage(root, map(json.dumps, rows), stage, root / "audit", workers=2)
            self.assertEqual(report, dict(staged=1, rejected=3))
            self.assertEqual(len((root / "audit").read_text().splitlines()), 4)
            self.assertEqual(c.stage_one(root, review, stage), next(stage.iterdir()).name)
            out = root / "batch"
            with self.assertRaises(ValueError):
                list(c.records(stage, workers=0))
            self.assertEqual(c.freeze(stage, [old], out, workers=2)["accepted"], 1)
            self.assertEqual(c.load(out, [old])[1].shape, (1, 8, 2))
            with self.assertRaises(ValueError):
                c.freeze(stage, [out / "release/bounded"], root / "repeat")
            next((out / "release/original").glob("*/download")).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                c.load(out, [old])
            next(stage.glob("*/derived.stl")).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                list(c.records(stage))

    def test_genus_evidence_requires_individual_review_and_three_handle_gap(self):
        a = dict(normalized_sha256="old", vertices=102, faces=200, area_mm2=10.0, volume_mm3=1.0)
        b = dict(a, vertices=96)
        x = np.ones(38)
        row = dict(asset_id="web27-example", evidence={})
        self.assertTrue(c.old.conflicts(row, b, x, [a], [x]))
        row["evidence"]["reviewed_distinct"] = {"old": "different projects and loop counts"}
        self.assertFalse(c.old.conflicts(row, b, x, [a], [x]))
        self.assertTrue(c.old.conflicts(row, dict(b, vertices=98), x, [a], [x]))
        row["asset_id"] = "web26-example"
        self.assertTrue(c.old.conflicts(row, b, x, [a], [x]))

    def test_siblings_stay_one_project_with_history_and_geometry_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = demo.fixture(root, "old", demo.pod(5) * [1, 1, 0.1])
            demo.manifest(root, [fixture])
            old = root / "old"
            c.o.build(root / "inventory.jsonl", old)
            items = []
            for name, scale in (("first", 1), ("second", 8), ("first", 0.2)):
                tri = geometry.read(RAW, ".obj")
                tri[:, :, 0] *= scale
                raw = c.intake24.binary(tri)
                (root / "part.stl").write_bytes(raw)
                review = dict(
                    sample(raw), file="part.stl", member="part.stl", reviewed_component=name
                )
                items.append(c.candidate(root, review))
            # A re-export with identical normalized geometry is still excluded.
            tri = geometry.read(RAW, ".obj") * 2
            raw = c.intake24.binary(tri)
            (root / "part.stl").write_bytes(raw)
            items.append(
                c.candidate(
                    root,
                    dict(
                        sample(raw), file="part.stl", member="part.stl", reviewed_component="copy"
                    ),
                )
            )
            out = root / "batch"
            self.assertEqual(
                c.intake24.prepare_records(items, [old], out, "fixture"),
                dict(accepted=2, excluded=2),
            )
            with self.assertRaisesRegex(ValueError, "no eligible geometry"):
                c.intake24.prepare_records(
                    items, [out / "release/bounded"], root / "again", "fixture"
                )

    def test_large_input_header_is_bounded(self):
        with self.assertRaises(ValueError):
            geometry.read(b"x" * 80 + (2**32 - 1).to_bytes(4, "little"), ".stl")
