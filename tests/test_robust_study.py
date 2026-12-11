import unittest
import numpy as np
import torch

from scripts import robust_panel as panel, robust_study as study, train_detail


class RobustStudy(unittest.TestCase):
    def test_exact_boundaries(self):
        base = [640, 645, 630, 631]
        result = study.choose(base, 625, 150, 300, 660, 670)
        self.assertTrue(all(result[k] for k in ("rule6", "rule7", "extension")))
        self.assertEqual(result["arm"], "P4")
        for ordinary, shifted in ((624, 300), (625, 299)):
            result = study.choose(base, ordinary, 150, shifted, 659, 669)
            self.assertFalse(any(result[k] for k in ("rule6", "rule7", "extension")))
        self.assertIsNone(study.choose(base, 625, 150, 300)["rule7"])

    def test_corruption(self):
        def sample(seed):
            g = torch.Generator().manual_seed(seed)
            fields = torch.randn((96, 6, 32, 32), generator=g)
            before = fields.clone()
            mask = torch.ones_like(fields, dtype=torch.bool)
            mode = train_detail.defects(fields, mask, g)
            normal = mode < 0.5
            patch = mode >= 0.75
            corr = ~(patch | normal)
            self.assertTrue(normal.any() and patch.any() and corr.any())
            self.assertTrue(torch.equal(before[~corr], fields[~corr]))
            self.assertTrue(mask[~patch].all())
            self.assertTrue(((mask[patch].float().mean((-1, -2)) - 0.9).abs() < 0.051).all())
            self.assertTrue(
                torch.allclose(
                    fields[corr].square().mean((-1, -2)),
                    torch.ones_like(mode[corr, None]),
                    atol=1e-5,
                )
            )
            self.assertGreater(float((fields[corr, ..., 1:] * fields[corr, ..., :-1]).mean()), 0.8)
            return mode

        self.assertTrue(torch.equal(sample(60), sample(60)))
        self.assertFalse(torch.equal(sample(60), sample(61)))

    def test_draft_control_keeps_draw_and_wall_angle(self):
        # The original tapered extrusion was invalid on this draw.
        i = 135
        rng = np.random.default_rng([panel.START["extra"], i])
        w, length, h = rng.uniform([68, 62, 24], [100, 92, 42])
        xyz = panel.drafted_box(i).reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(xyz, axis=0), [w, length, h], atol=1e-6)
        top = xyz[np.isclose(xyz[:, 2], xyz[:, 2].max())]
        np.testing.assert_allclose(
            np.ptp(top[:, :2], axis=0), np.array([w, length]) - 2 * h * np.tan(np.deg2rad(12))
        )

    def test_scope_and_shifts(self):
        for i in range(8):
            tri = panel.novel(i * 20)
            self.assertTrue(np.isfinite(tri).all())
        _, _, clean = panel.scan_frame.capture(None, tri, [60, 75000000])
        ordinary, spikes, mis = [
            panel.shift(clean, [60, 75000000], k) for k in ("ordinary", "spikes", "misregistration")
        ]
        for prefix in panel.camera.VIEWS:
            mask = ordinary[prefix + "mask"]
            delta = abs(spikes[prefix + "depth_mm"] - ordinary[prefix + "depth_mm"])
            self.assertTrue(np.array_equal(mask, spikes[prefix + "mask"]))
            self.assertTrue(np.all((delta == 0) | ((delta >= 1.999) & (delta <= 5.001))))
            self.assertEqual(np.count_nonzero(delta), sum(round(x.sum() * 0.005) for x in mask))
            self.assertFalse(
                np.array_equal(mis[prefix + "depth_mm"], ordinary[prefix + "depth_mm"])
            )
            self.assertFalse(mis[prefix + "depth_mm"][~mis[prefix + "mask"]].any())

    def test_targets(self):
        t = dict(
            n=2000, complete=1080, returned=560, returned_complete=476, returned_geometry_v3=544
        )
        final = {
            "test": t,
            **{p: dict(n=panel.SIZE[p], wrong=3) for p in ("extra", "novel", "scope", "new")},
        }
        continuous = {
            p: dict(n=500, complete=250 if p == "ordinary" else 150) for p in panel.SHIFTS
        }
        raw = dict(n=2000, executable=1960, exact=1200)
        rescan = dict(n=1000, exact=650)
        result = study.targets(raw, final, continuous, rescan)
        self.assertTrue(all(all(v) if isinstance(v, list) else v for v in result.values()))
        final["new"]["wrong"] = 4
        self.assertFalse(study.targets(raw, final, continuous, rescan)["K3"][-1])
        t["n"] -= 1
        with self.assertRaises(ValueError):
            study.targets(raw, final, continuous, rescan)


class Transfer(unittest.TestCase):
    def test_prediction_allowlist(self):
        from scripts.prediction_replay import safe

        valid = [
            ["box", 40.0, 32.0, 18.0],
            ["blind", "top", 0.0, 0.0, 5.0, 4.0],
            ["move", 0.0, 0.0, 0.0],
        ]
        self.assertEqual(safe([valid, valid]), [valid, valid])
        for bad in (
            [["message", "private"]],
            [["move", 0, 0, "private"]],
            [["move", 0, np.nan, 0]],
        ):
            with self.assertRaises(ValueError):
                safe([valid, bad])

    def test_reuse_matches_full_regeneration(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder / "ordinary-0000.npz", **panel.generate("ordinary", 0))
            for variant in ("spikes", "misregistration", "patch"):
                new = panel.recapture(folder, variant, 0)
                for k, v in panel.generate(variant, 0).items():
                    np.testing.assert_array_equal(new[k], v)
