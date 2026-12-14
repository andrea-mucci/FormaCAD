import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.data import camera
from formacad.eval import scan_frame
from formacad.kernel import program
from formacad.models import opening_specialist as specialist
from scripts import fine_windows, train_detail, train_specialist, window_examples

CODE = [["box", 60, 55, 22], ["through", "top", 0, 0, 5], ["move", 1, -2, 3]]


class FineWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = program.triangles(CODE)
        cls.obs = dict(center_mm=np.array([1.0, -2.0, 3.0]), pitch_mm=1.0)

    def test_quarter_pitch_bilateral_crops_match_full_render_for_all_axes(self):
        for view in range(6):
            w = specialist.Window(1, view, 63.4, 64.7, 5)
            depth, hit, meta = fine_windows.render(self.mesh, self.obs, [w])
            self.assertEqual(depth.shape, (1, 2, 32, 32))
            self.assertEqual(meta[0, 2], 20)
            # Build a larger independent reference image centred at the crop
            # midpoint with the same pixel-centre convention as the scanner.
            axis = view % 3
            frame = self.obs["center_mm"].copy()
            xy = np.array([w.x, w.y])
            origin = np.floor((xy + 0.5) * 4 - 0.5) - 15
            frame[[(axis + 1) % 3, (axis + 2) % 3]] += (origin + 15.5 - 255.5) * 0.25
            native = camera.render(self.mesh, dict(center_mm=frame, pitch_mm=0.25))
            for channel, side in enumerate((view, (view + 3) % 6)):
                prefix = "negative_" if side >= 3 else ""
                sign = -1 if side >= 3 else 1
                np.testing.assert_array_equal(
                    hit[0, channel], native[prefix + "mask"][axis, 48:80, 48:80]
                )
                np.testing.assert_allclose(
                    depth[0, channel],
                    sign * native[prefix + "depth_mm"][axis, 48:80, 48:80],
                    atol=1e-5,
                )

    def test_new_rays_keep_fractional_location_and_missing_observations(self):
        windows = [specialist.Window(1, 2, 63.45, 63.4, 5)]
        image, meta = fine_windows.acquire(
            self.mesh, self.obs, windows, seed=[62, 1], sigma=0, dropout=0
        )
        np.testing.assert_allclose(meta[0], [-0.2, -0.4, 20], atol=1e-5)
        self.assertTrue((image[0, :, 15, 15] == 0).all())
        self.assertGreater(image[0, 1].sum(), 0)
        self.assertLess(image[0, 1].sum(), 32**2)
        np.testing.assert_array_equal(image[0, 1], image[0, 3])
        for condition in (
            "patch",
            "correlated",
            "ordinary",
            "misregistration",
            "tilt",
            "eroded",
            "bias",
            "spikes",
        ):
            kwargs = dict(seed=[62, 5], sigma=0.15, dropout=0.08, condition=condition)
            a, _ = fine_windows.acquire(self.mesh, self.obs, windows, **kwargs)
            b, _ = fine_windows.acquire(self.mesh, self.obs, windows, **kwargs)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)
            self.assertTrue((a[:, ::2][a[:, 1::2] == 0] == 0).all())

    def test_prediction_uses_fitted_centre_and_supplied_scan_only(self):
        model = specialist.Specialist("V2").eval()
        draft = [CODE[0], ["blind", "top", 1.1, 0, 5, 6], CODE[-1]]
        settings = dict(mesh=self.mesh, seed=62, sigma=0.1, dropout=0.05)
        with patch.object(fine_windows, "acquire", wraps=fine_windows.acquire) as sensor:
            results = fine_windows.predict(model, self.obs, draft, **settings)
        self.assertAlmostEqual(sensor.call_args.args[2][0].x, 64.6)
        self.assertEqual(set(results), {1})
        self.assertAlmostEqual(sum(results[1].values()), 1, places=5)

    def test_same_design_defects_as_native_sensor(self):
        seed = 629
        with patch.object(train_specialist, "SHARD", 2):
            settings = fine_windows._settings(seed, "cpu")
        generator = torch.Generator().manual_seed(seed)
        draws = torch.rand((2, 2), generator=generator)
        mask = torch.ones(2, 6, 128, 128, dtype=torch.bool)
        mask = train_detail.dropout(mask, 0.02 + 0.13 * draws[1], generator)
        noise = torch.randn(mask.shape, generator=generator)
        modes = train_detail.defects(noise, mask, generator)
        expected = torch.stack([0.05 + 0.45 * draws[0], 0.02 + 0.13 * draws[1], modes], 1)
        np.testing.assert_array_equal(settings, expected.numpy())

    def _fixture(self, root):
        rows = []
        for start, other in window_examples.plan():
            rng = np.random.default_rng([train_specialist.SEED, start, int(other)])
            choices = rng.integers(2, size=train_specialist.SHARD)
            examples = []
            for i, choice in enumerate(choices):
                if other:
                    mesh, code = fine_windows.unsupported_shapes.other(i)
                    seed = [62, 117_000_000 + i]
                else:
                    code, mesh = fine_windows.readable.sample(i)
                    seed = [i, int(choice)]
                examples.append(scan_frame.capture(code, mesh, seed))
            data = {k: np.stack([ex[2][k] for ex in examples]) for k in camera.CAMERA_FIELDS}
            data["program"] = [json.dumps(ex[0]) for ex in examples]
            jitter = np.array([[0.25, -0.3, 1.08]])
            batch = train_specialist.examples(data, start, choices, jitter, rng, other)
            rows.append(window_examples.describe(batch, int(rng.integers(2**63 - 1))))
        locations, indices, seeds = zip(*rows, strict=True)
        path = root / "crops.npz"
        np.savez(
            path,
            locations=np.concatenate(locations),
            indices=np.concatenate(indices, axis=1),
            noise=np.array(seeds, dtype="<i8"),
            counts=[len(x) for x in locations],
        )
        return path

    def test_worker_regenerates_only_ordered_crops_and_offline_verifier(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(train_specialist, SHARD=2, COUNT=2, OTHER=2),
        ):
            from collections import Counter

            root = Path(tmp)
            folder = root / "specialist"
            cache = folder / "windows"
            cache.mkdir(parents=True)
            path = self._fixture(root)
            proofs, shards, totals = [], {}, Counter()
            for desc in fine_windows._descriptors(path):
                settings = fine_windows._settings(desc[3], "cpu")
                job = cache, desc, settings
                with patch.object(camera, "render", side_effect=AssertionError("full frame")):
                    name, proof = fine_windows._worker(job)
                    self.assertEqual(fine_windows._worker(job), (name, proof))
                self.assertAlmostEqual(proof["projection"]["max_px"], np.hypot(0.25, 0.3))
                self.assertAlmostEqual(proof["projection"]["scale"][0], 1.08)
                proofs.append(proof)
                shards[name] = proof["sha256"]
                with np.load(cache / name, allow_pickle=False) as data:
                    self.assertEqual(set(data.files), {"V2", "labels", "meta"})
                    np.testing.assert_array_equal(data["labels"], desc[6])
                    self.assertEqual(data["V2"].shape, (len(desc[6]), 4, 32, 32))
                    self.assertTrue(np.isfinite(data["V2"]).all())
                    totals.update(specialist.CLASSES[k] for k in data["labels"])
            summary = dict(
                protocol="V3",
                side=32,
                zoom=4,
                layer_layout="V2",
                designs=2,
                other=2,
                counts=dict(totals),
                shards=shards,
                proofs=proofs,
                peak_bytes=0,
                crops=fine_windows.common.digest(path),
            )
            release = folder / "windows.json"
            release.write_text(json.dumps(summary))
            fine_windows.verify(root, path, trained=False)
            model = specialist.Specialist("V2")
            source = fine_windows.common.digest(release)
            weights = folder / "V2.pt"
            torch.save(
                dict(
                    schema=specialist.SCHEMA,
                    variant="V2",
                    classes=specialist.CLASSES,
                    weights=model.state_dict(),
                    source=source,
                ),
                weights,
            )
            report = dict(
                parameters=sum(p.numel() for p in model.parameters()),
                source=source,
                peak_bytes=0,
                weights=fine_windows.common.digest(weights),
                examples=sum(totals.values()),
                updates=train_specialist.EPOCHS,
            )
            (folder / "V2.json").write_text(json.dumps(report))
            fine_windows.verify(root, path)
            proofs[0]["indices"] = proofs[1]["indices"]
            release.write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                fine_windows.verify(root, path, trained=False)

    def test_projection_rejects_class_view_or_count_mismatch(self):
        refs = specialist.locations(CODE, self.obs["center_mm"], 1)
        through = specialist.CLASSES.index("through")
        for crops, labels in (
            (refs, [through + 1]),
            ([refs[0]._replace(view=5)], [through]),
            ([], []),
        ):
            with self.assertRaises(ValueError):
                list(fine_windows._check_projection(crops, labels, CODE, refs, False))

    def test_cli_fails_closed_outside_temporary_approved_run(self):
        for env, flags in (
            ({}, ["--temporary", "--v2-missed"]),
            ({"RUNPOD_POD_ID": "test"}, ["--temporary"]),
        ):
            with (
                patch.dict("os.environ", env, clear=True),
                patch("sys.argv", ["fine", "root", "crops.npz", *flags]),
                patch.object(fine_windows.private_io, "disable_crash_dumps"),
                patch.object(fine_windows, "prepare") as prepare,
                patch("torch.set_num_threads"),
            ):
                with self.assertRaises(ValueError):
                    fine_windows.main()
                prepare.assert_not_called()
