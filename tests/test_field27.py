from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import adapt26, adapt27, field26, field27 as f, field27_train as train


class HighResolution(unittest.TestCase):
    def test_opposed_tangents_and_missing_rays(self):
        p = np.array(
            [[0.3, 0.5, 0.5], [0.7, 0.5, 0.5], [0.3, 0.6, 0.5], [0.7, 0.6, 0.5], [0.3, 0.5, 0.6]]
        )
        n = np.zeros_like(p)
        n[:, 0] = np.sign(p[:, 0] - 0.5)
        front = np.full((3, 62, 62), -np.inf)
        x = f.evidence(p, n, front, np.array([[0.39, 0.5, 0.5], [0.2, 0.5, 0.5]]))
        self.assertEqual(x.shape, (2, f.WIDTH))
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(x[0, 26], 0)
        self.assertLess(x[0, 31], 0)
        self.assertGreater(x[1, 26], 0)
        self.assertLess(x[1, 31], 0)

    def test_register_chunk_replay(self):
        arrays = dict(
            points_mm=np.eye(3).repeat(2, axis=0),
            normals=np.eye(3).repeat(2, axis=0),
            center_mm=np.zeros(3),
            depth_mm=np.ones((3, 64, 64)),
            mask=np.ones((3, 64, 64), bool),
            pitch_mm=np.array(0.05),
        )
        x, y, _ = train.sample(2)
        model = train.fit(torch.from_numpy(x), torch.from_numpy(y).float(), steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema=f.SCHEMA, model=model.state_dict()), path)
            coarse = f.predict(model, arrays, 32)
            self.assertEqual(coarse.shape, (32,) * 3)
            with patch.object(f, "CHUNK", 1109):
                np.testing.assert_allclose(coarse, f.predict(f.load(path), arrays, 32), atol=1e-6)
            self.assertEqual(f.predict(model, arrays).shape, (64,) * 3)
            with self.assertRaises(ValueError):
                f.predict(model, arrays, 512)

    def test_private_guard_and_no_chaining(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "bounded/index.jsonl"
            index.parent.mkdir()
            index.write_bytes(b"first")
            weights = root / "weights.pt"
            torch.save(
                dict(schema=f.SCHEMA, private=True, protected_indexes=[adapt26.digest(index)]),
                weights,
            )
            f.check_release(weights, root)
            index.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                f.check_release(weights, root)
            with self.assertRaisesRegex(ValueError, "synthetic checkpoint"):
                adapt27.train(weights, root, [], root / "out")
            with self.assertRaisesRegex(ValueError, "synthetic checkpoint"):
                adapt27.evaluate(weights, None, root, root / "out")

    def test_reference_grid_diagnostics_do_not_modify_labels(self):
        y = np.ones((8, 8, 8), bool)
        y[:, 3, 3] = False
        y[5, 5, 5] = False
        original = y.copy()
        audit = adapt27.label_audit(y, 2)
        self.assertEqual(audit["source_genus"], 2)
        self.assertEqual(audit["dominant_tunnels"], 1)
        self.assertEqual(audit["filled_cells"], 1)
        np.testing.assert_array_equal(y, original)

    def test_original_field_replay(self):
        rng = np.random.default_rng(27)
        points = rng.random((32, 3))
        normals = np.tile([1.0, 0.0, 0.0], (32, 1))
        obs = points, normals, np.ones((3, 62, 62))
        q = field26.grid(4)
        model = field26.Model().eval()
        x = field26.evidence(*obs, q.reshape(-1, 3))
        expected = model(torch.from_numpy(x)).detach().numpy().reshape((4,) * 3) >= 0
        with patch.object(f, "CHUNK", 7):
            np.testing.assert_array_equal(train.reference26(model, obs, q), expected)

    def test_thin_detail_score(self):
        y = np.ones((5, 5, 5), bool)
        pred = y.copy()
        pred[2] = False
        result = train.metrics(pred, y, y)
        self.assertAlmostEqual(result["iou"], 0.8)
        self.assertAlmostEqual(result["boundary_error"], 0.2)
        self.assertEqual(result["components_exact"], 0)

    def test_uncapped_openings_and_exterior(self):
        y = np.ones((2, 16, 16), bool)
        y[0, 2:14:3, 4] = False
        y[1, 0:4, :] = False
        np.testing.assert_array_equal(train.sections(y), [[1, 4], [1, 0]])
        row = train.metrics(np.ones_like(y), y, np.ones_like(y))
        self.assertEqual(row["section_pairs_exact"], 0.5)
        self.assertEqual(row["section_hole_count_mae"], 2.0)

    def test_synthetic_audit_rejects_private_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema=f.SCHEMA, private=True), path)
            with self.assertRaisesRegex(ValueError, "synthetic checkpoint"):
                train.synthetic(path, f.SCHEMA)
