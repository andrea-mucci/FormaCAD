import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import organic16 as o, organic16_demo as demo, organic16_mesh as mesh


class Mesh(unittest.TestCase):
    def test_cube_known_geometry_and_views(self):
        v = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            float,
        )
        quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        tri = np.array([v[list(face)] for a, b, c, d in quads for face in ((a, b, c), (a, c, d))])
        meta, a = mesh.targets(tri, 256)
        self.assertEqual(meta["area_mm2"], 6)
        self.assertEqual(meta["volume_mm3"], 1)
        self.assertTrue(np.allclose(a["depth_mm"][:, 1:-1, 1:-1], 0.5))
        self.assertEqual(int(a["mask"].sum()), 3 * 62**2)
        self.assertTrue(np.allclose(np.max(abs(a["points_mm"] - 0.5), axis=1), 0.5))
        self.assertTrue(np.allclose(((a["points_mm"] - 0.5) * a["normals"]).sum(1), 0.5))

    def test_depth_preserves_front_across_batches(self):
        tri = demo.pod(3)
        meta = mesh.inspect(tri)[0]
        depth, mask, pitch = mesh.depth_views(tri, meta)
        reverse = mesh.depth_views(tri[::-1], meta)
        np.testing.assert_array_equal(reverse[0], depth)
        np.testing.assert_array_equal(reverse[1], mask)
        self.assertEqual(reverse[2], pitch)
        # Compare the batched projection with independent per-face projections.
        projected = np.roll(tri - np.asarray(meta["center_mm"]), -1, axis=2)
        expected = np.full((mesh.SIDE, mesh.SIDE), -np.inf)
        row, col = np.indices(expected.shape)
        xx = (col - (mesh.SIDE - 1) / 2) * pitch
        yy = (row - (mesh.SIDE - 1) / 2) * pitch
        for first, second, third in projected:
            a, b, c = second - first
            d, e, f = third - first
            det = a * e - b * d
            if abs(det) < 1e-14 * pitch * pitch:
                continue
            x, y, z = first
            u = ((xx - x) * e - (yy - y) * d) / det
            v = ((yy - y) * a - (xx - x) * b) / det
            inside = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
            expected[inside] = np.maximum(expected[inside], (z + u * c + v * f)[inside])
        np.testing.assert_array_equal(mask[0], np.isfinite(expected))
        np.testing.assert_allclose(depth[0][mask[0]], expected[mask[0]], atol=1e-6)

    def test_bad_geometry(self):
        t = demo.pod(3)
        for invalid in [
            t[:-1],
            t[:, ::-1],
            np.concatenate((t, t + 100)),
            np.concatenate((t, t[:1])),
            t * np.nan,
        ]:
            with self.assertRaises(ValueError):
                mesh.inspect(invalid)
        with self.assertRaises(ValueError):
            mesh.read_mesh(b"mtllib external.mtl", ".obj")
        with self.assertRaises(ValueError):
            mesh.read_mesh(b"solid x\nfacet normal 0 0 0", ".stl")
        with self.assertRaises(ValueError):
            mesh.read_mesh(b"gcode", ".3mf")

    def test_synthetic_report(self):
        path = Path(__file__).resolve().parents[1] / "results/gen16/organic.json"
        self.assertEqual(demo.benchmark(), json.loads(path.read_text()))


class Dataset(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "dataset"
        self.a = demo.fixture(self.root, "a", demo.pod(3))
        self.b = demo.fixture(self.root, "b", demo.pod(4), "test")

    def build(self, *rows, **kw):
        o.build(demo.manifest(self.root, rows), self.out, samples=64, **kw)
        return json.loads((self.out / "quarantine.json").read_text())

    def test_bounded_binary_worker(self):
        # Exercise the identical isolation path on a tiny generated mesh.
        tri = demo.pod(4)
        raw = demo.encode(tri, "binary")
        with patch.object(o, "MAX_FACES", 10):
            with self.assertRaisesRegex(ValueError, "facet limit"):
                o.preprocess(raw, ".stl", 1, 64, self.root / "small.npz", 10)
            result = o.preprocess(raw, ".stl", 2, 64, self.root / "large.npz", mesh.BINARY_LIMIT)
            expected, arrays = mesh.targets(mesh.read_mesh(raw, ".stl") * 2, 64)
            self.assertEqual(result, expected)
            with np.load(self.root / "large.npz", allow_pickle=False) as got:
                for k, v in arrays.items():
                    np.testing.assert_array_equal(got[k], v)
            with self.assertRaisesRegex(ValueError, "open mesh"):
                o.preprocess(
                    demo.encode(tri[:-1], "binary"),
                    ".stl",
                    1,
                    64,
                    self.root / "bad.npz",
                    mesh.BINARY_LIMIT,
                )
        with self.assertRaisesRegex(ValueError, "invalid binary STL limit"):
            self.build(self.a, binary_limit=mesh.BINARY_LIMIT + 1)

    def test_large_worker_timeout(self):
        import subprocess

        with (
            patch.object(o, "MAX_FACES", 10),
            patch.object(o.subprocess, "run", side_effect=subprocess.TimeoutExpired("worker", 90)),
        ):
            with self.assertRaisesRegex(ValueError, "time limit"):
                o.preprocess(
                    demo.encode(demo.pod(4), "binary"),
                    ".stl",
                    1,
                    64,
                    self.root / "timeout.npz",
                    mesh.BINARY_LIMIT,
                )

    def test_permissions_before_read_and_ancestry(self):
        self.a["rights"]["local_training"] = "deny"
        self.b.update(parent_asset_ids=["a"], split="train")
        with patch.object(o, "blob", side_effect=AssertionError("read unauthorized source")):
            errors = self.build(self.b, self.a)
        self.assertEqual(errors, {"a": "permission withheld or unknown", "b": "parent unavailable"})
        self.assertEqual((self.out / "index.jsonl").read_text(), "")
        self.assertFalse(list(self.out.rglob("*.npz")))

    def test_caption_needs_own_permission(self):
        self.a["caption"] = dict(
            origin="human", status="reviewed", creator_credit="test", creator_id="t"
        )
        self.assertIn("permission", self.build(self.a)["a"])

    def test_repeated_hash_conflict(self):
        denied = self.a | dict(asset_id="blocked", status="pending_review")
        self.assertEqual(self.build(self.a, denied)["a"], "conflicting permission records")

    def test_creator_holdout(self):
        self.assertEqual(set(self.build(self.a, self.b, creator_holdout=True)), {"a", "b"})

    def test_transitive_family_parent_conflict(self):
        c = demo.fixture(self.root, "c", demo.pod(5), "train")
        c["family_id"] = self.a["family_id"]
        self.b["parent_asset_ids"] = ["c"]
        self.assertEqual(set(self.build(self.a, self.b, c)), {"a", "b", "c"})

    def test_missing_and_cyclic_parents(self):
        self.a["parent_asset_ids"] = ["missing"]
        self.b["parent_asset_ids"] = ["b"]
        self.assertEqual(self.build(self.a, self.b), dict(a="missing parent", b="cyclic ancestry"))

    def test_hash_and_scale(self):
        self.a["units"] = "cm"
        self.b["sha256"] = "0" * 64
        self.assertEqual(self.build(self.a, self.b), {"b": "content digest mismatch"})
        item = json.loads((self.out / "index.jsonl").read_text())
        self.assertEqual(item["mesh"]["extent_mm"][2], 480)
        self.assertEqual(item["provenance"]["rights"]["weight_release"], "unknown")
        with self.assertRaises(FileExistsError):
            self.build(self.a)

    def test_paths_and_ids(self):
        (self.root / "alias.obj").symlink_to(self.root / self.b["path"])
        self.a["path"] = "../a.obj"
        self.b["path"] = "alias.obj"
        self.assertEqual(set(self.build(self.a, self.b)), {"a", "b"})
        with self.assertRaises(ValueError):
            o.inventory(demo.manifest(self.root, [self.a, self.a]))
        with self.assertRaises(ValueError):
            o.inventory(demo.manifest(self.root, [self.a | dict(asset_id="../escape")]))
