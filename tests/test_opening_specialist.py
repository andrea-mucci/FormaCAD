import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from formacad.models import aligned, opening_specialist as specialist
from scripts import train_detail, train_specialist

BOX = ["box", 80, 60, 30]
MOVE = ["move", 0, 0, 0]


def _observation():
    shape = (3, 128, 128)
    mask = np.ones(shape, bool)
    depth = np.full(shape, 15, np.float32)
    return dict(
        center_mm=np.zeros(3),
        pitch_mm=np.array(1.0),
        mask=mask,
        negative_mask=mask,
        depth_mm=depth,
        negative_depth_mm=-depth,
    )


class SpecialistTests(unittest.TestCase):
    def test_native_preserves_opposite_values_masks_and_subpixels(self):
        depth = torch.zeros(1, 6, 128, 128)
        mask = torch.ones_like(depth, dtype=torch.bool)
        depth[0, 2, 60, 61] = 4
        depth[0, 5, 60, 61] = -12
        mask[0, 5, 61, 61] = False
        tiles, meta = specialist.native(
            depth,
            mask,
            torch.tensor([0, 0]),
            torch.tensor([2, 5]),
            torch.tensor([[61.25, 60.75], [61.6, 60.05]]),
            torch.tensor([8.0, 8.0]),
            torch.tensor([1.0]),
        )
        self.assertEqual(tiles.shape, (2, 4, 32, 32))
        self.assertEqual(tiles[0, :, 15, 15].tolist(), [0.5, 1, 1.5, 1])
        self.assertEqual(tiles[1, :, 15, 15].tolist(), [1.5, 1, 0.5, 1])
        self.assertEqual(tiles[0, :, 16, 15].tolist(), [0, 1, 0, 0])
        self.assertEqual(meta[0].tolist(), [-0.25, 0.25, 8])
        torch.testing.assert_close(tiles[0, :2], tiles[1, 2:])

    def test_native_clips_missing_boundaries_without_wrapping(self):
        depth = torch.ones(1, 6, 128, 128)
        mask = torch.ones_like(depth, dtype=torch.bool)
        tiles, _ = specialist.native(
            depth,
            mask,
            torch.tensor([0]),
            torch.tensor([5]),
            torch.tensor([[0.5, 127.9]]),
            torch.tensor([45.0]),
            torch.tensor([1.0]),
        )
        self.assertTrue(torch.isfinite(tiles).all())
        self.assertEqual(tiles[0, 1].sum(), 17 * 16)
        self.assertEqual(tiles[0, 1, 14, 14], 0)
        self.assertEqual(tiles[0, 1, 15, 15], 1)

    def test_control_is_original_sampler_even_across_designs(self):
        g = torch.Generator().manual_seed(62)
        pixels = torch.randn((2, 6, 128, 128), generator=g).half()
        bank = torch.ones((2, 20))
        bank[1, 7] = 0.8
        owners = torch.tensor([1, 0, 0])
        view = torch.tensor([5, 2, 1])
        xy = torch.tensor([[5.0, 3.0], [63.2, 45.0], [75.0, 40.0]])
        span = torch.tensor([9.0, 10.0, 15.0])
        actual = specialist.control(pixels, bank, owners, view, xy, span)
        loc = aligned.Locations(view[:, None], xy[:, None], span[:, None], None)
        expected = aligned.tiles(aligned.channels(pixels, bank)[owners], bank[owners, 7], loc)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_training_noise_matches_original_mixed_defects(self):
        depth = torch.ones(5, 6, 32, 32)
        depth[:, 3:] = -1
        mask = torch.ones_like(depth, dtype=torch.bool)
        center, pitch = torch.zeros(5, 3), torch.ones(5)
        noisy, seen = train_specialist.sensor(depth, mask, 423)
        actual = train_detail.measured(noisy, seen, center, pitch, 8)
        expected = train_detail.present(depth, mask, center, pitch, None, 8, 423, corrupt=True)
        for a, b in zip(actual, expected[:-1], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)

    def test_pattern_placement_jitter_and_matched_probe(self):
        truth = [BOX, ["counterbore", "top", -10, 0, 3, 0, 6, 2], ["linear", 2, 20, 0], MOVE]
        draft = [BOX, ["blind", "top", 11, 0, 5, 4], MOVE]
        obs = _observation()
        samples = specialist.jitter(truth, draft, obs)
        self.assertEqual(samples, [(1.0, 0.0, 5 / 6)])
        scores = {1: {k: float(k == "counterbore") for k in specialist.CLASSES}}
        probe = specialist.probe(truth, draft, scores, 1)
        result = specialist.summarize(probe)
        self.assertTrue(result["passed"])
        self.assertEqual(result["bins"]["step/6-8"], dict(n=1, specialist=1, network=0))
        self.assertEqual(result["confusion"]["network"][3][1], 1)
        self.assertEqual(specialist.probe(truth, None, {}, 1), [])
        self.assertFalse(specialist.summarize([])["passed"])

    def test_location_uses_fitted_pose_all_copies_and_y_raster(self):
        code = [BOX, ["pocket", "front", 4, 6, 5, 11, 7], ["linear", 2, 10, 0], ["yaw", 90.0], MOVE]
        windows = specialist.locations(code, np.zeros(3), 1)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].index, windows[1].index)
        self.assertEqual(windows[0].view, 4)
        self.assertEqual(windows[0].span, 11)
        np.testing.assert_allclose(windows[0][2:4], [69.5, 93.5])
        tilted = specialist.locations(code, np.zeros(3), 1, [0, 0, -90])
        np.testing.assert_allclose(tilted[1][2:4], [69.5, 77.5])

    def test_equal_bounded_models_and_frozen_load(self):
        sizes = []
        code = [BOX, ["slot", "top", 1, 2, 14, 7, 5], ["linear", 2, 16, 0], MOVE]
        with tempfile.TemporaryDirectory() as folder:
            for variant in specialist.VARIANTS:
                model = specialist.Specialist(variant).eval()
                sizes.append(sum(p.numel() for p in model.parameters()))
                path = Path(folder) / "model.pt"
                record = dict(
                    schema=specialist.SCHEMA,
                    variant=variant,
                    classes=specialist.CLASSES,
                    weights=model.state_dict(),
                )
                torch.save(record, path)
                restored = specialist.load(path)
                scores = specialist.predict(restored, _observation(), code)
                self.assertEqual(set(scores), {1})
                self.assertAlmostEqual(sum(scores[1].values()), 1, places=5)
                self.assertEqual(specialist.predict(model, _observation(), None), {})
                torch.save(record | dict(classes=specialist.CLASSES[::-1]), path)
                with self.assertRaises(ValueError):
                    specialist.load(path)
        self.assertEqual(sizes[0], sizes[1])
        self.assertLessEqual(sizes[0], 600000)

    def test_joint_p1_threshold_and_fallback_order(self):
        def probe(overall, step):
            return dict(
                passed=overall >= 82 and step >= 70,
                bins={
                    "all/4-8": dict(specialist=overall, n=100),
                    "step/4-8": dict(specialist=step, n=100),
                },
            )

        choose = train_specialist.choose
        self.assertEqual(choose(dict(V1=probe(82, 70), V2=probe(90, 85))), "V1")
        self.assertEqual(choose(dict(V1=probe(90, 69), V2=probe(82, 70))), "V2")
        self.assertEqual(choose(dict(V1=probe(81, 69), V2=probe(81, 70))), "V2")


class TransportTests(unittest.TestCase):
    def test_isolated_variant_binds_order_images_classes_and_subpixels(self):
        from unittest.mock import patch

        x = np.arange(16, dtype=np.float16).reshape(2, 2, 2, 2)
        labels = np.array([3, 5])
        meta = np.array([[0, 0, 4], [0, 0, 8]], dtype=np.float32)
        rows = (x, labels, meta)
        report = dict(
            source="isolated", examples_sha256=train_specialist.example_digest("V2", *rows)
        )
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "windows.json").write_text("{}")
            with patch.object(train_specialist, "arrays", return_value=rows):
                train_specialist.verify_release(folder, "V2", report)
                with self.assertRaises(ValueError):
                    train_specialist.verify_release(folder, "V1", report)
            for i in range(3):
                changed = list(rows)
                changed[i] = rows[i][::-1]
                with patch.object(train_specialist, "arrays", return_value=changed):
                    with self.assertRaisesRegex(ValueError, "changed paired examples"):
                        train_specialist.verify_release(folder, "V2", report)

    def test_isolated_crops_preserve_order_and_geometry_without_residuals(self):
        from scripts import window_examples

        images = [
            specialist.Window(3, 5, 58.22, 38.16, 8.19),
            specialist.Window(-1, 2, 67.23, 81.15, 15.0),
        ]
        loc, key, noise = window_examples.describe(([0, 7], images, [0, 8]), 11)
        owners, windows, labels = window_examples.restore(loc, key)
        self.assertEqual(noise, 11)
        self.assertEqual(owners.tolist(), [0, 7])
        self.assertEqual(labels.tolist(), [0, 8])
        self.assertEqual([x[1:] for x in windows], [x[1:] for x in images])
        key[1, 0] = 6
        with self.assertRaises(ValueError):
            window_examples.restore(loc, key)

    def test_joint_sensor_can_vary_but_crops_annotations_and_capture_must_match(self):
        from scripts import window_examples

        local = dict(shards={"paired": "local"}, counts={"through": 2})
        other = dict(
            local,
            shards={"paired": "worker"},
            sources=["original"],
            annotations=["coordinates"],
            crops="training",
        )

        def verify(worker):
            return window_examples.validate(
                local, worker, ["original"], ["coordinates"], "training"
            )

        self.assertEqual(verify(other), 0)
        for key in ("sources", "annotations", "crops", "counts", "shards"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify({**other, key: {}})

    def test_cannot_mix_regenerated_variants(self):
        from scripts import check_readability as common

        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            paired, remote = folder / "windows.json", folder / "regenerated.json"
            paired.write_text("local")
            remote.write_text("remote")
            report = dict(source=common.digest(remote), examples=12)
            common.freeze(
                folder / "equivalence.json", dict(**report, release=common.digest(paired))
            )
            train_specialist.verify_release(folder, "V2", report)
            with self.assertRaises(ValueError):
                train_specialist.verify_release(
                    folder, "V1", dict(report, source=common.digest(paired))
                )
            remote.write_text("changed")
            with self.assertRaises(ValueError):
                train_specialist.verify_release(folder, "V2", report)


class QuarterPitchSelectionTests(unittest.TestCase):
    def test_only_extend_same_drafts_after_miss_and_prioritize_first_pass(self):
        from scripts import probe_fine

        def result(right, step, passed=False):
            return dict(
                passed=passed,
                confusion={"network": [[2]]},
                bins={
                    "all/4-8": dict(n=100, specialist=right),
                    "step/4-8": dict(n=20, specialist=step),
                },
            )

        controls = dict(V1=result(80, 14), V2=result(81, 10))
        self.assertEqual(probe_fine.extend(controls, result(81, 11))["selected"], "V3")
        self.assertEqual(probe_fine.extend(controls, result(80, 17))["selected"], "V2")
        changed = result(90, 17, True)
        changed["bins"]["all/4-8"]["n"] = 101
        with self.assertRaises(ValueError):
            probe_fine.extend(controls, changed)
        controls["V1"] = result(83, 14, True)
        self.assertEqual(probe_fine.extend(controls, result(99, 18, True))["selected"], "V1")
        controls["V2"] = result(83, 14, True)
        with self.assertRaises(ValueError):
            probe_fine.extend(controls, result(99, 18, True))
