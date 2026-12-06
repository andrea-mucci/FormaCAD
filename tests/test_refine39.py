from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import fusion38, organic37_capture, refine39 as r, refine39_data as data
from cadbench import refine39_train as train, refine39_eval as evaluate


class Refinement(unittest.TestCase):
    def test_budget_uses_observation_and_zxy_coordinates(self):
        a = np.zeros((32,) * 3)
        p = np.array([[0.99, 0, 0.5]])
        ids = r.select(a, p, 1)
        xyz = r.Q[ids]
        self.assertEqual(len(set(ids)), 8)
        np.testing.assert_array_equal((xyz * 32).astype(int), np.tile([31, 0, 16], (8, 1)))
        self.assertEqual(r.select(a, p, 0).size, 0)
        for bad in (-1, True, 32769):
            with self.assertRaises(ValueError):
                r.select(a, p, bad)

    def test_transition_selection_without_samples_and_fixed_tie_order(self):
        a = np.zeros((32,) * 3)
        a[10:] = 1
        p = np.empty((0, 3))
        ids = r.select(a, p, 20)
        self.assertEqual(len(ids), 160)
        np.testing.assert_array_equal(ids, r.select(a, p, 20))
        self.assertTrue(np.all(np.isin((r.Q[ids, 2] * 32).astype(int), [9, 10])))

    def test_cell_centres_and_sparse_update(self):
        a = np.broadcast_to(np.arange(32, dtype=float)[:, None, None] / 31, (32,) * 3)
        linear = r.interpolate(a)
        self.assertAlmostEqual(linear[1, 0, 0], 0.25 / 31)
        head = r.Head()
        for p in head.parameters():
            torch.nn.init.zeros_(p)
        x = np.zeros((2, r.WIDTH), np.float32)
        ids = np.array([8, 17])
        pred = r.apply(head, linear, ids, x)
        self.assertEqual(np.sum(pred != linear), 2)
        np.testing.assert_array_equal(pred.flat[ids], [0.5, 0.5])

    def test_exact_grid_can_disagree_with_source_and_miss_opening(self):
        a = np.ones((9,) * 3, bool)
        result = evaluate.metrics(a, a, [1, 1, 0])
        self.assertEqual(result["grid_exact"], 1)
        self.assertEqual(result["source_exact"], 0)
        self.assertEqual(result["boundary_f1"], 1.0)
        b = a.copy()
        b[:, 4, 4] = False
        result = evaluate.metrics(a, b, [1, 1, 0])
        self.assertLess(result["boundary_f1"], 1.0)
        self.assertEqual(result["grid_exact"], 0)
        self.assertEqual(result["tunnels_exact"], 0)

    def test_alias_and_fine_target_overlap_rejected(self):
        a = dict(key="a", grid="x", group="real_train", identities=["creator"])
        b = dict(key="b", grid="y", group="real_test", identities=["other"])
        data.validate([a, b])
        for change in (
            dict(key="a"),
            dict(grid="x"),
            dict(identities=["creator"]),
            dict(group="invalid"),
        ):
            with self.assertRaises(ValueError):
                data.validate([a, dict(b, **change)])

    def test_fit_and_private_export_round_trip(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(9)
        x = torch.randn(32, r.WIDTH)
        head, loss = train.fit(x, (x[:, :2] > 0).float(), 1, 2)
        self.assertTrue(np.isfinite(loss).all())
        model = fusion38.Fusion().eval()
        rng = np.random.default_rng(1)
        points = rng.random((32, 3))
        normals = np.tile([0.0, 0.0, 1.0], (32, 1))
        cams = [None, None, np.ones((4, 4))]
        with tempfile.TemporaryDirectory() as tmp:
            weights, obs, out = (Path(tmp) / k for k in ("weights", "obs.npz", "out.npz"))
            state = dict(
                schema=r.SCHEMA,
                private=True,
                redistribution="deny",
                weight_release="deny",
                parent=model.state_dict(),
                model=head.state_dict(),
            )
            torch.save(state, weights)
            np.savez(
                obs,
                points=points,
                normals=normals,
                depth_z=cams[2],
                center_mm=np.zeros(3),
                span_mm=np.ones(3),
            )
            r.export(weights, obs, out, cap=2)
            pred, _, _, meta = organic37_capture.archive(out)
            self.assertEqual(meta["available_xyz"], [False, False, True])
            linear = r.interpolate(r.coarse(model, (points, normals, cams)))
            self.assertEqual(np.count_nonzero(pred != linear), 16)
            with self.assertRaises(FileExistsError):
                r.export(weights, obs, out, cap=0)
            torch.save(dict(state, weight_release="allow"), weights)
            with self.assertRaises(ValueError):
                r.load(weights)

    def test_exposed_faces_are_weighted_in_physical_units(self):
        from cadbench.refine39_surface import surface, distance

        span = np.array([10.0, 2.0, 1.0])
        p = surface(np.ones((2, 3, 4), bool), np.zeros(3), span, 20000, 1)
        on = np.isclose(np.abs(p), span / 2)
        self.assertTrue(on.any(1).all())
        # Two end faces total four square units out of sixty-four.
        self.assertAlmostEqual(on[:, 0].mean(), 4 / 64, delta=0.01)
        self.assertEqual(distance(p, p, 1), dict(mean=0.0, p95=0.0))

    def test_capture_hash_detects_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "example.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed capture"):
                data.read(Path(tmp), dict(key="example", sha256="incorrect"))

    def test_registered_box_can_be_entirely_occupied(self):
        from unittest.mock import patch

        obs = (np.zeros((20, 3)), np.zeros((20, 3)), np.ones((3, 2, 2)), np.zeros(3), np.ones(3))
        solid = np.ones((64,) * 3, bool)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(data, "actual", return_value=(obs, solid, "box", [1, 0, 0])),
        ):
            row = data.prepare((Path(tmp), "real_test", ()))
            self.assertTrue(data.read(Path(tmp), row)["truth"].all())
            self.assertEqual(evaluate.metrics(solid, solid)["boundary_f1"], 1.0)

    def test_count_guard_blocks_cavity_and_split_but_allows_surface_shift(self):
        from cadbench.refine39_guard import guard

        a = np.zeros((64,) * 3)
        a[16:48, 16:48, 16:48] = 1
        b = a.copy()
        b[20, 20, 20] = 0
        b[32] = 0
        b[15, 24:29, 24:29] = 1
        c = guard(a, b)
        self.assertEqual(c[20, 20, 20], 1)
        self.assertTrue(c[32].any())
        self.assertTrue(c[15].any())
        self.assertEqual(evaluate.betti(c >= 0.5), [1, 0, 0])

    def test_count_guard_preserves_existing_tunnel_and_avoids_new_islands(self):
        from cadbench.refine39_guard import guard

        a = np.ones((64,) * 3)
        a[:, :, 0:4] = 0
        a[:, 32, 32] = 0
        b = a.copy()
        b[:, 32, 32] = 1
        b[8, 8, 0] = 1
        c = guard(a, b)
        self.assertEqual(c[8, 8, 0], 0)
        self.assertEqual(evaluate.betti(c >= 0.5), [1, 1, 0])
        np.testing.assert_array_equal(guard(a, a), a)
