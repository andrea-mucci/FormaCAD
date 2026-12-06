from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import feedback41 as m, feedback41_fit as fit, feedback41_train as train


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = dict(
            m.organic28.design(1), height_mm=55.0, floor_fraction=0.2, through=0, twist=0.05
        )
        _, cls.obs = m.organic28.sample(cls.r)

    def test_direct_ignores_render_and_feedback_measures_it(self):
        exact = m.data.render(self.r, self.obs)
        other = m.data.render(dict(self.r, height_mm=52.0), self.obs)
        np.testing.assert_array_equal(
            m.features(self.r, self.obs, exact, "direct"),
            m.features(self.r, self.obs, other, "direct"),
        )
        self.assertFalse(
            np.allclose(
                m.features(self.r, self.obs, exact, "feedback"),
                m.features(self.r, self.obs, other, "feedback"),
            )
        )
        self.assertAlmostEqual(m.levels(exact)[0], 55, places=4)
        self.assertEqual(fit.mismatch(m.planes(exact), m.planes(exact), 1.0), 0)

    def test_fit_keeps_topology_and_never_increases_registered_loss(self):
        draft = dict(self.r, height_mm=53.0, radius_mm=self.r["radius_mm"] * 0.98)
        r, a = fit.refine(self.obs, draft, draft, steps=1)
        self.assertLess(a["final"], a["initial"])
        self.assertAlmostEqual(r["height_mm"], 55, places=3)
        for k in ("channels", "through", "lobes"):
            self.assertEqual(r[k], draft[k])
        with self.assertRaises(ValueError):
            fit.refine(self.obs, draft, dict(draft, through=1))

    def test_noisy_cap_and_invalid_views(self):
        rng = np.random.default_rng(41)
        z = self.obs["depth_mm"]
        h, _ = m.levels(dict(self.obs, depth_mm=z + rng.normal(0, 0.1, z.shape)))
        self.assertAlmostEqual(h, 55, delta=0.1)
        with self.assertRaises(ValueError):
            m.levels(dict(self.obs, mask=np.zeros_like(z, bool)))

    def test_fit_roundtrip_and_parent_binding(self):
        image = m.data.render(self.r, self.obs)
        x = torch.from_numpy(m.features(self.r, self.obs, image, "feedback")).repeat(3, 1)
        y = torch.zeros(3, len(m.j.RANGES))
        net = train.fit(x, y, torch.ones_like(y, dtype=torch.bool), 4101, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.pt"
            info = dict(
                **m.data.PRIVATE,
                schema=m.SCHEMA,
                editor="editor",
                arm="feedback",
                weights=net.state_dict(),
            )
            torch.save(info, path)
            r = m.correct(m.load(path, "editor"), self.r, self.obs, image)
            self.assertEqual(r["channels"], self.r["channels"])
            with self.assertRaises(ValueError):
                m.load(path, "other")
            torch.save(dict(info, weight_release="allow"), path)
            with self.assertRaises(ValueError):
                m.load(path, "editor")

    def test_split_and_capture_checks(self):
        meta = dict(
            **m.data.PRIVATE, **{k: [dict(index=i, key=k)] for k, i in m.data.START.items()}
        )
        m.data.validate(meta)
        meta["test"][0]["key"] = "train"
        with self.assertRaises(ValueError):
            m.data.validate(meta)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "1.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed capture"):
                m.data.read(Path(tmp), dict(index=1, sha256="other"))

    def test_exclusion_checks_old_mesh_archives(self):
        from cadbench.feedback41_audit import exclude

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(
                **m.data.PRIVATE, **{k: [dict(index=i, key=k)] for k, i in m.data.START.items()}
            )
            m.organic16.write(root / "manifest.json", meta)
            history = root / "previous.json"
            m.organic16.write(history, dict(rows=[dict(key="other")]))
            archive = root / "prior.npz"
            np.savez(archive, hashes=np.array(["test"]))
            with self.assertRaisesRegex(ValueError, "collision"):
                exclude(root, [history], [archive], root / "audit.json")
            np.savez(archive, hashes=np.array(["older"]))
            exclude(root, [history], [archive], root / "audit.json")
            self.assertTrue((root / "audit.json").exists())

    def test_floor_evidence_remains_advisory(self):
        r = m.floor_review(self.r, self.obs)
        self.assertTrue(r["inspect_floor_section"])
        self.assertEqual(r["predicted_z_mm"], 11.0)
        empty = dict(self.obs, normals=np.zeros_like(self.obs["normals"]))
        self.assertIsNone(m.floor_review(self.r, empty)["possible_sample_z_mm"])
