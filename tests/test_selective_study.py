"""Fresh cohorts, bounded sensing, and independent decisions on the same fit."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from formacad.inspect import rescan
from formacad.kernel import program
from formacad.models import opening_specialist as specialist
from scripts import (
    equal_windows,
    replication_panel,
    selective_capture as capture,
    selective_panel as panel,
    selective_study as study,
)

BOX = ["box", 56, 49, 18]
MOVE = ["move", -1, 2, 1]
CODE = [
    BOX,
    ["through", "top", 10, 0, 5],
    ["counterbore", "top", -8, 0, 3, 0, 6, 2],
    ["linear", 2, 0, 12],
    MOVE,
]
CENTER = np.array(MOVE[1:], dtype=float)
WINDOWS = specialist.locations(CODE, CENTER, 1)


def scores(kind):
    return {k: float(k == kind) for k in specialist.CLASSES}


NATIVE = {1: scores("through"), 2: scores("counterbore")}


class SelectiveTests(unittest.TestCase):
    def test_domain_and_scope_balance(self):
        identities = {tuple(panel.seed(k, i)) for s in panel.GROUPS for k, i in panel.plan(s)}
        self.assertEqual(len(identities), 1580)
        self.assertEqual(sum(panel.SIZE.values()), 1980)
        self.assertTrue(all(k[0] == 64 for k in identities))
        self.assertTrue(
            min(k[1] for k in identities) > max(replication_panel.START.values()) + 1000
        )
        self.assertEqual(len({tuple(panel.seed(k, 1)) for k in panel.SHIFT}), 1)
        keys = [panel.scope_key("mouth", i) for i in range(360)]
        self.assertEqual(len(set(keys)), 360)
        self.assertEqual([x for x, _ in keys[:160]], list(range(160)))
        self.assertEqual(Counter(x // 20 for x, _ in keys[160:]), {1: 100, 6: 100})
        with self.assertRaises(ValueError):
            panel.scope_key("near", 120)
        with self.assertRaises(ValueError):
            next(panel.generate(("test", "mouth"), 0))

    def test_selection_prefers_small_step_once_and_skips_large_agreement(self):
        self.assertEqual([w.index for w in WINDOWS], [1, 2, 2])
        self.assertEqual(rescan.request(CODE, WINDOWS, NATIVE, 1), 1)
        self.assertIsNone(rescan.request(CODE, WINDOWS[:1], NATIVE, 0.4))
        self.assertIsNone(rescan.request(CODE, [], {}, 1))
        self.assertEqual(rescan.request(CODE, WINDOWS[:1], {1: scores("point")}, 0.4), 0)
        for value in (float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                rescan.request(CODE, WINDOWS, NATIVE, value)

    def test_paired_selected_rays_and_budget(self):
        calls = []

        def acquire(w, i):
            calls.append(i)
            return equal_windows.Capture((w.index,), np.full((1, 4, 64, 64), i), np.zeros((1, 3)))

        def predict(model, sample):
            self.assertIn(model, ("V4", "V5"))
            for k, x in zip(sample.indices, sample.image, strict=True):
                self.assertEqual(WINDOWS[int(x[0, 0, 0])].index, k)
            return {k: scores("blind") for k in sample.indices}

        models = dict(V4="V4", V5="V5")
        with patch.object(equal_windows, "predict", side_effect=predict) as classifier:
            for choice in (None, 1):
                calls.clear()
                result = capture.policies(NATIVE, WINDOWS, choice, acquire, models, controls=False)
                self.assertEqual(calls, [] if choice is None else [1])
                self.assertEqual(set(result), {"native", "selective"})
                self.assertEqual(result["selective"][1], NATIVE[1])
            calls.clear()
            result = capture.policies(NATIVE, WINDOWS, 1, acquire, models, controls=True)
            self.assertEqual(calls, [1, 0, 2])
            self.assertIs(
                classifier.call_args_list[-3].args[1], classifier.call_args_list[-2].args[1]
            )
            self.assertEqual(result["previous"], result["selective"])
            self.assertEqual(result["selective"][2], scores("blind"))
            self.assertEqual(result["blanket"][1], scores("blind"))
            self.assertEqual(NATIVE[2], scores("counterbore"))

    def test_fresh_noisy_acquisition_on_every_shift(self):
        mesh = program.triangles(CODE)
        obs = dict(center_mm=CENTER, pitch_mm=1)
        for name in panel.SHIFT:
            at = capture.simulator(mesh, obs, name, [64, 128], 0.2, 0.1)
            sample = at(WINDOWS[1], 1)
            self.assertEqual(sample.indices, (2,))
            self.assertEqual(sample.image.shape, (1, 4, 64, 64))
            self.assertTrue(np.isfinite(sample.image).all())
            self.assertTrue((sample.image[:, ::2][sample.image[:, 1::2] == 0] == 0).all())
            np.testing.assert_array_equal(sample.image, at(WINDOWS[1], 1).image)
            self.assertFalse(np.array_equal(sample.image, at(WINDOWS[1], 2).image))

    def test_independent_native_decision_survives_sensor_timeout(self):
        checks = dict(guard=True, reliable=False)
        fitted = dict(
            windows=3,
            choice=1,
            base=dict(code=CODE),
            decision=dict(code=CODE, verified=checks, returned=checks, veto="blind patch"),
        )
        obs = dict(center_mm=CENTER, pitch_mm=1)
        meta = dict(panel="test", truth=CODE, noise_mm=0.1, dropout=0.1)
        grade = dict(executable=1, complete=1, exact=1, geometry_v3=1)
        with (
            patch.object(study.deadline, "bounded", side_effect=TimeoutError),
            patch.object(study.prior, "grade", return_value=grade),
        ):
            result = study.compute(obs, meta, None, 2, fitted, None)
        self.assertEqual(result["arms"]["native"]["returned"], checks)
        self.assertEqual(result["arms"]["native"]["complete"], 1)
        for name in ("previous", "selective", "blanket"):
            self.assertEqual(result["arms"][name]["failure"], "TimeoutError")
            self.assertFalse(any(result["arms"][name]["returned"].values()))
            self.assertEqual(result["arms"][name]["types"], {"through": [0, 1], "step": [0, 1]})

    def test_veto_and_ask_cannot_grant_returns(self):
        draft = Mock(code=CODE)
        view = dict(supported_verifiers=dict(offset="pass"), checks=dict(radial=1, s1=0))
        signals = dict(confidence=1.0, other=0, mandatory=False, uncertain=[])
        with (
            patch.object(study.scan_screen, "measure", return_value=view),
            patch.object(study.mouth_guard, "measure", return_value=dict(reason="pass")),
            patch.object(
                study.scan_reliability, "measure", return_value=dict(reason="pilot slope")
            ),
        ):
            result = study.route(None, draft, signals, {})
            self.assertEqual(result["returned"], dict(guard=True, reliable=False))
            self.assertFalse(
                any(
                    study.route(None, draft, dict(signals, mandatory=True), {})["returned"].values()
                )
            )
            view["supported_verifiers"]["offset"] = "fail"
            self.assertFalse(any(study.route(None, draft, signals, {})["verified"].values()))

    def test_receipt_rejects_modified_result_or_identity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "design.json"
            proof = dict(weights="fixed", sensor="locked")
            with patch.object(study.common, "cool"):
                study.prior.attempt(path, proof, lambda _: dict(complete=0))
            hashes = {"design": study.common.digest(path)}
            self.assertEqual(study.checked(path, proof, hashes)["complete"], 0)
            with self.assertRaises(ValueError):
                study.checked(path, dict(proof, sensor="changed"), hashes)
            row = json.loads(path.read_text())
            path.write_text(json.dumps(dict(row, complete=1)))
            with self.assertRaises(ValueError):
                study.checked(path, proof, hashes)
