import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from formacad.data import axial_examples
from formacad.eval import axial as evaluation
from formacad.kernel import axial_program
from formacad.models import axial, train_axial


class AxialLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth, cls.obs = axial_examples.generate("train", 0)

    def test_translation_and_permutation(self):
        delta = np.array([117.0, -91.0, 48.0])
        moved = dict(
            self.obs,
            points_mm=self.obs["points_mm"] + delta,
            center_mm=self.obs["center_mm"] + delta,
        )
        original = axial.features(self.obs)
        for a, b in zip(original, axial.features(moved), strict=True):
            torch.testing.assert_close(a, b)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            net = axial.AxialEncoder().eval()
            pred = axial.predict(net, self.obs)
            moved["points_mm"] = moved["points_mm"][::-1]
            moved["normals"] = moved["normals"][::-1]
            other = axial.predict(net, moved)
        np.testing.assert_allclose(np.array(pred["center"]) + delta, other["center"])
        np.testing.assert_allclose(
            evaluation.values(pred)[:5], evaluation.values(other)[:5], rtol=1e-5
        )

    def test_linked_dimensions_and_masked_depth(self):
        result = axial.decode(self.obs, torch.tensor([3.0, 4.0, 0.0, -1.0]))
        axial_program.validate(result)
        self.assertEqual(result["width"], result["length"])
        self.assertEqual(result["height"], result["depth"])
        logits = torch.zeros(1, 4, requires_grad=True)
        axial.loss(logits, axial.target(result)[None]).backward()
        self.assertEqual(float(logits.grad[0, 3]), 0)

    def test_train_split_boundary_and_save(self):
        with self.assertRaises(ValueError):
            train_axial.tensors(None, "test", "cpu")
        with self.assertRaises(ValueError):
            train_axial.private_output(Path(__file__).parent / "unwanted")
        data = tuple(t[None] for t in (*axial.features(self.obs), axial.target(self.truth)))
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as folder:
            fit = train_axial.fit(data, data, 43, 1, "cpu")
            path = Path(folder) / "weights.pt"
            torch.save(dict(**fit, schema=axial.SCHEMA, private=True), path)
            axial_program.validate(axial.predict(axial.load(path), self.obs))
            torch.save(dict(**fit, schema=axial.SCHEMA, private=False), path)
            with self.assertRaises(ValueError):
                axial.load(path)

    def test_denominators_and_tied_threshold(self):
        row = dict(
            score=0.1,
            errors=[0.0] * 8,
            blind=True,
            passed=True,
            topology=True,
            operations=True,
            reopened=True,
            edited=True,
        )
        good = dict.fromkeys(evaluation.RUNGS, row)
        bad = dict.fromkeys(evaluation.RUNGS)
        limits = evaluation.thresholds([[good, good]] * 4)
        result = evaluation.summary([[good, good], [bad, bad]], [[good, good]], limits)
        for metrics in result["rungs"].values():
            self.assertEqual(metrics["attempts"], 4)
            self.assertEqual(metrics["passed"], 2)
            self.assertEqual(metrics["selected"], 2)
            self.assertEqual(metrics["unsupported_selected"], 2)
            self.assertEqual(metrics["risk_curve"][-1]["coverage"], 0.5)

    def test_missing_and_corrupt_observations(self):
        with self.assertRaises(ValueError):
            axial.features(dict(self.obs, mask=np.zeros_like(self.obs["mask"])))
        with self.assertRaises(ValueError):
            axial.decode(self.obs, torch.full((4,), float("nan")))

    def test_complete_report_and_evidence_pairing(self):
        from formacad.eval.axial_report import render

        failed = dict.fromkeys(evaluation.RUNGS)
        pair = [failed, failed]
        evidence = dict(
            rays_only=True,
            validation=[pair] * 96,
            cases=[pair] * 128,
            unsupported=[pair] * 54,
            ablations=[[[0.0, 1.0]] * 3] * 256,
        )
        report = evaluation.aggregate(evidence)
        self.assertEqual(report["rungs"]["network"]["attempts"], 256)
        self.assertEqual(report["rungs"]["solver"]["unsupported_attempts"], 108)
        self.assertEqual(render(report).count("| e · Raw network"), 4)
        evidence["cases"][0] = [failed, dict(failed, box=dict(score=1))]
        with self.assertRaises(ValueError):
            evaluation.aggregate(evidence)
        evidence["cases"].pop()
        with self.assertRaises(ValueError):
            evaluation.aggregate(evidence)
