from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import field26 as f, field26_train as train


class Field(unittest.TestCase):
    def test_axes_and_empty_rays(self):
        q = f.grid()
        np.testing.assert_allclose(q[1, 2, 3], np.array([2.5, 3.5, 1.5]) / 32)
        p = np.random.default_rng(4).random((16, 3))
        n = np.tile([1.0, 0, 0], (16, 1))
        views = np.ones((3, 62, 62))
        views[0, 31:, 0:31] = -np.inf
        x = f.evidence(p, n, views, np.array([[0.2, 0.6, 0.1], [0.2, 0.1, 0.6]]))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[:, 13], [0, 1])

    def test_permuting_xyz_preserves_evidence(self):
        rng = np.random.default_rng(9)
        p = rng.random((28, 3))
        n = rng.normal(size=p.shape)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        q = rng.random((53, 3))
        a, b, c = rng.random((3, 62, 62))
        before = f.evidence(p, n, [a, b, c], q)
        after = f.evidence(p[:, ::-1], n[:, ::-1], [c.T, b.T, a.T], q[:, ::-1])
        np.testing.assert_allclose(before, after, atol=1e-6)

    def test_fit_replay_registered_observations(self):
        x, y, _ = train.sample(2)
        m = train.fit(torch.tensor(x), torch.tensor(y, dtype=torch.float32), steps=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema=f.SCHEMA, model=m.state_dict()), path)
            arrays = dict(
                points_mm=np.eye(3).repeat(2, axis=0),
                normals=np.eye(3).repeat(2, axis=0),
                center_mm=np.zeros(3),
                depth_mm=np.ones((3, 64, 64)),
                mask=np.ones((3, 64, 64), bool),
                pitch_mm=np.array(0.05),
            )
            a = f.predict(m, arrays)
            self.assertEqual(a.shape, (32, 32, 32))
            self.assertTrue(((a >= 0) & (a <= 1)).all())
            np.testing.assert_array_equal(a, f.predict(f.load(path), arrays))
            arrays["normals"] *= 0
            with self.assertRaises(ValueError):
                f.predict(m, arrays)
            torch.save(dict(schema="other"), path)
            with self.assertRaises(ValueError):
                f.load(path)
