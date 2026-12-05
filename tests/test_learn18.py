import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cadbench import learn18 as l, learn18_data as d, learn18_geometry as g
from cadbench.learn18_search import rank
from cadbench import multi17, organic16 as o, organic16_demo as demo
from cadbench.multi17_shapes import mesh
from cadbench.organic16_mesh import targets


class Learning(unittest.TestCase):
    def test_renderer_matches_reference_after_rotation(self):
        rng = np.random.default_rng(18)
        tri = g.rotate(mesh("pear", "balanced", "twisted", 3), rng)
        _, reference = multi17.features(targets(tri)[1])
        images = g.project(g.normalize(tri))
        np.testing.assert_allclose(images, reference.numpy(), atol=1e-6)
        visible, hull = g.surfaces(images)
        self.assertGreater(len(hull), 32)
        self.assertLessEqual(np.abs(visible).max(), 1.001)
        self.assertLessEqual(np.abs(hull).max(), 1.02)

    def test_independent_frames_and_intrinsic_features(self):
        tri = mesh("mushroom", "tall", "smooth", 0)
        cloud, images = l.pair(tri, np.random.default_rng(7), True)
        same = l.pair(tri, np.random.default_rng(7), True)
        for a, b in zip(same, (cloud, images)):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(images, g.project(g.normalize(tri))))
        p = cloud[:, :3].astype(float)
        q = g.rotate(p, np.random.default_rng(9)) * 7 + 40
        np.testing.assert_allclose(g.describe(p), g.describe(q), atol=1e-7)

    def test_transitive_split_and_coarse_aliases(self):
        rows = {
            k: dict(
                project_id=k, family_id=k, source=k, sha256=k, creator_id="one", parent_asset_ids=[]
            )
            for k in "abcdefghijkl"
        }
        rows["b"]["project_id"] = "a"
        rows["c"]["parent_asset_ids"] = ["b"]
        fp = {k: k for k in rows}
        fp["d"] = "c"
        sig = {"e": np.ones(52), "f": np.ones(52)}
        out = d.split(rows, fp, sig, {"d": "e"}, {"a"})
        self.assertEqual(len({out["group"][k] for k in "abcdef"}), 1)
        self.assertFalse(set("abcdef") & set(out["holdout"]))
        self.assertEqual(out["aliases"], 1)
        self.assertEqual(out["creator_overlap"], ["one"])

    def test_permission_and_digest_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = demo.fixture(root, "one", demo.pod(4))
            # Simulated metadata only, scoped to the temporary fixture.
            r["rights"]["license"] = "CC0 1.0"
            o.build(demo.manifest(root, [r]), root / "bounded")
            d.inspect_all([root])
            (root / r["path"]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                d.inspect_all([root])
            r["rights"]["local_training"] = "deny"
            demo.manifest(root, [r])
            with self.assertRaisesRegex(ValueError, "stale"):
                d.inspect_all([root])
            with self.assertRaisesRegex(ValueError, "permission"):
                d.triangles(root, r)

    def test_private_fit_and_reload(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng():
            root = Path(tmp)
            rows = []
            for i, (profile, aspect) in enumerate(
                zip(
                    ["ball", "pear", "hourglass", "mushroom", "spindle", "acorn"],
                    ["balanced", "tall", "squat", "balanced", "tall", "squat"],
                )
            ):
                r = demo.fixture(root, f"s{i}", mesh(profile, aspect, "smooth", 0))
                r["rights"]["license"] = "CC0 1.0"
                r["source"] = "synthetic/" + r["asset_id"]
                rows.append(r)
            o.build(demo.manifest(root, rows), root / "bounded")
            out = root / "fit"
            previous = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                report = l.run([root], [], {}, out)
            finally:
                torch.set_num_threads(previous)
            assignment = json.loads((out / "split.json").read_text())
            self.assertFalse(set(assignment["train"]) & set(assignment["holdout"]))
            self.assertEqual(
                report["rotated"]["learned"]["views_to_points"]["top5"],
                report["holdout"] * report["rotated_trials"],
            )
            model = l.load(out / "model.pt")
            gallery = sorted((root / "bounded/train").glob("*.npz"))
            for direction in ("points_to_views", "views_to_points"):
                distances = [r["distance"] for r in rank(model, gallery[0], gallery, direction)]
                self.assertEqual(distances, sorted(distances))
            with np.load(root / "bounded/train/s0.npz", allow_pickle=False) as arrays:
                for vector in l.encode(model, arrays):
                    self.assertEqual(vector.shape, (52,))
                    self.assertTrue(torch.isfinite(vector).all())
