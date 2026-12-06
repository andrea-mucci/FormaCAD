import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import joint30 as j, joint30_train as train, multi29 as m, organic28


class Joint(unittest.TestCase):
    def test_views_and_recovery_ignore_text(self):
        _, a = organic28.sample(organic28.design(4))
        expected = j.observe(a)
        d, mask, p = j.oblique(a.pop("triangles_mm"))
        a.update(oblique_mm=d, oblique_mask=mask, oblique_pitch_mm=p)
        torch.testing.assert_close(expected, j.observe(a))
        with self.assertRaises(ValueError):
            j.observe(dict(a, oblique_pitch_mm=-1))
        t = torch.tensor([m.tokens(m.SHIFT[0]), [0] * m.LENGTH])
        with torch.inference_mode():
            for size in j.SIZES:
                net = j.Joint(size).eval()
                scores = net(expected.repeat(2, 1, 1), t)
                self.assertEqual([v.shape[1] for v in scores], [5, 9, 6, 9])
                for v in scores[1:]:
                    torch.testing.assert_close(v[0], v[1], atol=1e-5, rtol=1e-5)
                if size == "scaled":
                    self.assertTrue(
                        1_000_000 < sum(p.numel() for p in net.parameters()) < 3_000_000
                    )

    def test_registered_fit_extrapolates_lobes_and_preserves_program(self):
        from cadbench.joint30_refine import control, refine

        r = dict(
            organic28.design(5), lobes=10, flute=0.12, twist=0.3, bend=0.04, aspect=1.0, waist=0.05
        )
        _, a = organic28.sample(r)
        baseline = control(a)
        self.assertLessEqual(baseline["through"], baseline["channels"])
        draft = dict(r, lobes=4, height_mm=60.0, radius_mm=r["radius_mm"] * 0.9)
        recovered = refine(draft, dict(points_mm=a["points_mm"], normals=a["normals"]))
        self.assertEqual(recovered["lobes"], 10)
        self.assertEqual(recovered["through"], draft["through"])
        self.assertLess(abs(recovered["height_mm"] - r["height_mm"]), 1e-4)
        self.assertLess(abs(recovered["radius_mm"] - r["radius_mm"]), 1.0)
        with self.assertRaisesRegex(ValueError, "registered"):
            refine(draft, dict(a, points_mm=a["points_mm"] + [0, 0, 1]))

    def test_equivalent_edits_and_calibration(self):
        r = dict(channels=1, through=0)
        logits = torch.tensor([1.0, -10.0, 1.0, -10.0, -10.0])
        self.assertEqual(j.decide(logits, r, 1.0, 0.95)["predicted_through"], 1)
        self.assertEqual(j.predict(None, None, "unknown", r)["status"], "ask")
        t, h = train.calibrate(logits[None], torch.tensor([4]), [r])
        self.assertEqual(j.decide(logits, r, t, h)["status"], "ask")
        self.assertEqual(
            j.decide(torch.tensor([-9.0, 9.0, -9.0, -9.0, -9.0]), r, 1.0, 0.0)["status"], "ask"
        )

    def test_splits_and_limits(self):
        seen = set(m.SHIFT)
        for groups in (train.TRAIN, train.CAL, train.NOVEL):
            train.language(groups)
            phrases = [s for g in groups for s in g]
            self.assertFalse(set(phrases) & seen)
            self.assertEqual(len(set(phrases)), len(phrases))
            seen.update(phrases)
        for i, (n, g) in enumerate(j.STATES):
            r = j.recipe(i, 5, np.full(9, 1.1))
            self.assertEqual((r["channels"], r["through"]), (n, g))
            self.assertLessEqual(r["bore_fraction"], 0.25 if n > 1 else 0.59)
            organic28.mesh(r)

    def test_training_device(self):
        with self.assertRaises(ValueError):
            train.trainer_for("invalid")
        r = organic28.design(2)
        _, arrays = organic28.sample(r)
        rows = [(j.observe(arrays)[0].numpy(), r)]
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        else:
            with self.assertRaisesRegex(ValueError, "unavailable"):
                train.trainer_for("cuda")
        for device in devices:
            with self.subTest(device=device):
                net = train.trainer_for(device)(rows, "small", 31, 2)
                self.assertFalse(net.training)
                self.assertTrue(all(v.device.type == "cpu" for v in net.parameters()))
                self.assertTrue(torch.isfinite(train.infer(net, rows, train.CAL)[0]).all())

    def test_fit_reload_reconstruct_edit(self):
        r = organic28.design(2)
        _, a = organic28.sample(r)
        rows = [(j.observe(a)[0].numpy(), r)]
        net = train.fit(rows, "small", 31, 2)
        scores = train.infer(net, rows, train.CAL)
        t, h = train.calibrate(*scores[:3])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "model.pt"
            state = dict(
                schema=j.SCHEMA,
                size=net.size,
                vocab=m.VOCAB,
                actions=m.ACTIONS,
                weights=net.state_dict(),
                temperature=t,
                threshold=h,
            )
            torch.save(state, ckpt)
            bundle = j.load(ckpt)
            draft = root / "draft"
            record = j.reconstruct(bundle[0], a, draft)
            self.assertTrue(record["review_required"])
            with np.load(draft / "observations.npz") as regenerated:
                m.validated_edit(
                    record,
                    regenerated,
                    root / "edit",
                    False,
                    lambda src, r: j.predict(bundle, src, "unknown", r),
                )
            decision = json.loads((root / "edit/decision.json").read_text())
            self.assertEqual(decision["status"], "ask")
            with self.assertRaises(ValueError):
                j.reconstruct(bundle[0], a, draft)
            torch.save(dict(state, temperature=0), ckpt)
            with self.assertRaisesRegex(ValueError, "calibration"):
                j.load(ckpt)
