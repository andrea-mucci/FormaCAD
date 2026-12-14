"""Small synthetic sensor fixtures only. Do not generate any benchmark designs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import readable
from formacad.eval import scan_frame
from formacad.kernel import program
from formacad.models import opening_specialist
from scripts import detail_panel, fine_acquisition as acquisition, fine_windows
from scripts import robust_panel, scope_geometry, specialist_panel as panel


DRAFT = [["box", 68, 51, 22], ["blind", "top", 1, 0, 5, 7], ["move", 13, -17, 7]]


class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = program.triangles([DRAFT[0], ["through", "top", 0, 0, 6], DRAFT[-1]])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        acquisition.configure(self.root)
        self.addCleanup(acquisition.configure, None)
        # Keep paired domains, replacing every actual panel seed.
        domains = {v: 900 + 100 * k for k, v in enumerate(sorted(set(panel.START.values())))}
        seeds = {k: domains[v] for k, v in panel.START.items()}
        for name, substitute in (
            ("sample", patch.object(readable, "sample", return_value=(object(), self.mesh))),
            ("scope", patch.object(panel, "mesh", return_value=(self.mesh, object(), 1))),
            ("seeds", patch.dict(panel.START, seeds)),
        ):
            setattr(self, name, substitute.start())
            self.addCleanup(substitute.stop)

    def lock(self):
        seals = {}
        for split in ("test", "shift"):
            captures = {detail_panel.key(name, 2): "fixture" for name in panel.GROUPS[split]}
            (self.root / (split + ".json")).write_text(json.dumps(captures))
            seals[split] = detail_panel.binding(captures)
        lock = dict(panels=seals, allowed={"example": ["test", "shift"]})
        (self.root / "selection.json").write_text(json.dumps(lock))

    def capture(self, name, index=2):
        seed = [62, panel.START[name] + index]
        kind = name.removeprefix("dev_")
        if kind in scope_geometry.SHIFTS:
            _, world, obs = scope_geometry.shifted(None, self.mesh, seed, kind)
        else:
            _, world, clean = scan_frame.capture(None, self.mesh, seed)
            if kind in robust_panel.SHIFTS:
                obs = robust_panel.shift(clean, seed, kind)
            else:
                obs = readable.noisy(clean, seed, noise=0.1 if kind in panel.SCOPE else None)
        return seed, world, obs

    def test_scoped_draw_order_pose_and_no_metadata_leak(self):
        self.lock()
        with patch.object(fine_windows, "predict", return_value={"result": 1}) as network:
            for name in (*panel.DEV_SCOPE, *panel.SCOPE):
                with self.subTest(panel=name):
                    seed, world, obs = self.capture(name)
                    obs.update(truth=object(), target=object(), program=object())
                    scores = acquisition.predict_at(None, obs, DRAFT, None, name, 2)
                    self.assertEqual(scores, {"result": 1})
                    self.scope.assert_called_with(name.removeprefix("dev_"), 2, panel.START[name])
                    _, frame, draft, _ = network.call_args.args
                    self.assertEqual(set(frame), {"pitch_mm", "center_mm"})
                    self.assertIs(draft, DRAFT)
                    kwargs = network.call_args.kwargs
                    self.assertEqual(set(kwargs), {"condition", "sigma", "dropout", "mesh", "seed"})
                    self.assertEqual(kwargs["seed"], seed)
                    self.assertEqual(kwargs["condition"], "ordinary")
                    self.assertEqual(kwargs["sigma"], 0.1)
                    self.assertEqual(kwargs["dropout"], readable._rng(1, seed).uniform(0.02, 0.15))
                    np.testing.assert_array_equal(kwargs["mesh"], world)
        self.sample.assert_not_called()

    def test_original_and_held_domains_and_all_sensor_conditions(self):
        self.lock()
        with patch.object(fine_windows, "predict", return_value={}) as network:
            for name in ("test", "held", "dev", *panel.DIAGNOSTIC, *panel.SHIFT):
                with self.subTest(panel=name):
                    seed, world, obs = self.capture(name)
                    acquisition.predict_at(None, obs, DRAFT, None, name, 2)
                    parameters = network.call_args.kwargs
                    np.testing.assert_array_equal(parameters["mesh"], world)
                    self.assertEqual(parameters["seed"], seed)
                    rng = readable._rng(1, seed)
                    self.assertEqual(parameters["sigma"], rng.uniform(0.05, 0.5))
                    self.assertEqual(parameters["dropout"], rng.uniform(0.02, 0.15))
                    self.assertEqual(
                        parameters["condition"],
                        (
                            "ordinary"
                            if name in ("test", "held", "dev")
                            else name.removeprefix("dev_")
                        ),
                    )
        self.sample.assert_any_call(panel.START["test"] + 2, held=False)
        self.sample.assert_any_call(panel.START["held"] + 2, held=True)
        self.assertEqual(self.sample.call_count, 5)  # test, held, dev, ordinary and tilt
        self.scope.assert_not_called()

    def test_cached_camera_prediction_matches_direct_fine_sensor(self):
        seed, world, obs = self.capture("dev")
        rng = readable._rng(1, seed)
        model = opening_specialist.Specialist("V2").eval()
        tilt = [0.2, 0.1, 0.0]
        direct = fine_windows.predict(
            model,
            obs,
            DRAFT,
            tilt,
            mesh=world,
            seed=seed,
            sigma=rng.uniform(0.05, 0.5),
            dropout=rng.uniform(0.02, 0.15),
        )
        self.assertEqual(acquisition.predict_at(model, obs, DRAFT, tilt, "dev", 2), direct)
        acquisition.configure(self.root)
        self.assertEqual(acquisition.predict_at(model, obs, DRAFT, tilt, "dev", 2), direct)
        self.sample.assert_called_once()
        [path] = (self.root / "fine-scans").glob("*.npz")
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"mesh", "sha256"})
            altered = data["mesh"] + 0.1
            old = data["sha256"]
        np.savez(path, mesh=altered, sha256=old)
        with self.assertRaisesRegex(ValueError, "changed V3 scan"):
            acquisition.predict_at(model, obs, DRAFT, tilt, "dev", 2)

    def test_wrong_camera_or_shift_never_reaches_classifier(self):
        _, _, obs = self.capture("dev")
        with patch.object(fine_windows, "predict") as network:
            for key in ("pitch_mm", "center_mm"):
                with self.assertRaisesRegex(ValueError, "camera frame"):
                    acquisition.predict_at(
                        None, dict(obs, **{key: obs[key] + 0.01}), DRAFT, None, "dev", 2
                    )
            with self.assertRaisesRegex(ValueError, "coarse observation"):
                acquisition.predict_at(None, obs, DRAFT, None, "dev_bias", 2)
            network.assert_not_called()

    def test_no_confirmation_without_lock_or_on_unsealed_cases(self):
        for name in ("test", "held", "near", "tilt", "train"):
            with self.assertRaises(ValueError):
                acquisition.predict_at(None, {}, None, None, name, 2)
        for i in (-1, True, 2.5, panel.SIZE["dev"]):
            with self.assertRaises(ValueError):
                acquisition.settings("dev", i)
        self.lock()
        with self.assertRaises(ValueError):
            acquisition.settings("test", 0)
        acquisition.settings("test", 2)
        (self.root / "test.json").write_text("{}")
        with self.assertRaises(ValueError):
            acquisition.settings("test", 2)
        for split in ("shift", "test", "dev", "devscope"):
            with self.assertRaises(ValueError):
                acquisition.prepare(self.root, split, 1)
        acquisition.configure(None)
        with self.assertRaises(ValueError):
            acquisition.settings("ordinary", 2)
        self.sample.assert_not_called()
        self.scope.assert_not_called()
