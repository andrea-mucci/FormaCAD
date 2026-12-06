import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from cadbench import demo23, organic16 as o, segment31 as seg, segment31_train as train
from cadbench.organic16_mesh import targets


class SegmentTests(unittest.TestCase):
    def test_points_match_generation(self):
        tri = demo23.fixture("holder")
        meta, obs = targets(tri)
        labels, views = train.samples(tri, meta["normalized_sha256"])
        self.assertTrue((labels < 0).any())
        self.assertGreater(len(np.unique(labels)), 3)
        for actual, key in zip(views["clean"], ("points_mm", "normals"), strict=True):
            np.testing.assert_array_equal(actual, obs[key])
        with self.assertRaises(ValueError):
            train.samples(tri, "wrong")

    def test_similarity_transform_and_order(self):
        rng = np.random.default_rng(12)
        p, n = rng.normal(size=(2, 160, 3))
        order = rng.permutation(len(p))
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        x = seg.features(p, n)
        y = seg.features(7 * p[order] @ rotation + 2, n[order] @ rotation)
        np.testing.assert_allclose(x[order], y, atol=1e-6)
        with self.assertRaises(ValueError):
            seg.features(p, n * 0)

    def test_distinct_parallel_regions(self):
        xy = np.indices((16, 16)).reshape(2, -1).T / 16
        p = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (0, 0.05)])
        n = np.tile([0, 0, 1], (len(p), 1))
        groups = seg.regions(p, n, np.ones(len(p)))
        np.testing.assert_array_equal(np.unique(groups, return_counts=True)[1], [256, 256])
        self.assertTrue((seg.regions(p, n, np.zeros(len(p))) == -1).all())
        with self.assertRaises(ValueError):
            seg.regions(p, n, np.full(len(p), np.nan))

    def test_matching_penalizes_splits_and_missing_regions(self):
        np.testing.assert_array_equal(train.region_counts([0, 0, 1, 1], [2, 3, -1, -1]), [1, 1, 1])
        np.testing.assert_array_equal(train.region_counts([-1, -1], [-1, -1]), [0, 0, 0])

    def test_eligibility(self):
        r = dict(
            status="reviewed",
            split="train",
            intended_use="training",
            parent_asset_ids=[],
            rights=dict(local_training="allow", license="CC0 1.0"),
        )
        self.assertTrue(train.permitted(r))
        for override in (
            dict(split="test"),
            dict(status="pending"),
            dict(intended_use="evaluation_only"),
            dict(parent_asset_ids=["other"]),
            dict(rights=dict(local_training="allow", license="Share Alike")),
            dict(rights=dict(local_training="deny", license="CC0 1.0")),
        ):
            self.assertFalse(train.permitted(r | override))

    def test_checkpoint_and_protected_release(self):
        rng = np.random.default_rng(2)
        p, n = rng.normal(size=(2, 64, 3))
        x = seg.features(p, n)
        y = x[:, 3] > 0.5
        y[:2] = [False, True]
        net = train.fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "model.pt"
            (root / "bounded").mkdir()
            index = root / "bounded/index.jsonl"
            index.write_bytes(b"test")
            torch.save(
                dict(
                    schema=seg.SCHEMA,
                    protected_indexes=[o.digest(index.read_bytes())],
                    model=net.state_dict(),
                ),
                path,
            )
            loaded = seg.load(path, root=root)
            np.testing.assert_array_equal(seg.planar(net, p, n), seg.planar(loaded, p, n))
            index.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                seg.load(path, root=root)

    def test_protected_identity_rejected_before_mesh_sampling(self):
        import json
        from unittest.mock import patch

        row = dict(
            asset_id="sample",
            status="reviewed",
            split="train",
            intended_use="training",
            parent_asset_ids=[],
            rights=dict(local_training="allow", license="CC0 1.0"),
        )
        item = dict(
            asset_id="sample", split="train", provenance=row, mesh=dict(normalized_sha256="same")
        )
        tags = {("normalized", "same")}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bounded"
            root.mkdir()
            (root / "summary.json").write_text(
                json.dumps(dict(inventory_sha256=o.digest_lines({"sample": row})))
            )
            with (
                patch.object(o, "inventory", return_value={"sample": row}),
                patch.object(train.catalog28, "protection", return_value=(tags, [])),
                patch.object(train.catalog28, "tags", return_value=tags),
                patch.object(train.intake22.transfer18, "records", return_value=[(item, b"")]),
                patch.object(train.learn18_data, "triangles") as read_mesh,
            ):
                with self.assertRaisesRegex(ValueError, "no eligible training meshes"):
                    train.training([root], [Path("excluded")])
                read_mesh.assert_not_called()
