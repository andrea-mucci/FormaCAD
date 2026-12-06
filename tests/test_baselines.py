"""No private files, pretrained weights or network calls are needed for anchor checks."""

import unittest

import numpy as np

from formacad.eval import baselines


class LadderTests(unittest.TestCase):
    def test_full_noisy_split_anchors(self):
        model = baselines.Baselines()
        scores = {"median": [], "box": []}
        height = []
        self.assertEqual((len(model.recipes), len(baselines.TEST)), (768, 96))
        for i in baselines.TEST:
            obs = baselines.capture(i, None, None)
            truth = baselines.fluted.design(i)
            for k, recipe in (("median", model.median), ("box", model.box(obs))):
                result = baselines.geometry_score(truth, recipe)
                scores[k].append(result["iou48"])
                if k == "box":
                    height.append(result["height_mae_mm"])
        baselines.check_anchors({k: dict(iou48=np.mean(v)) for k, v in scores.items()})
        self.assertAlmostEqual(float(np.mean(height)), 0.32, delta=0.02)
        training_obs = baselines.capture(baselines.TRAIN[0], None, None)
        self.assertEqual(model.nearest(training_obs), model.recipes[0])

    def test_report_contract_and_drift(self):
        scores = dict.fromkeys(baselines.RUNGS)
        scores.update(median=dict(iou48=0.407), box=dict(iou48=0.671))
        baselines.require_ladder(scores)
        for k in ("median", "box"):
            with self.assertRaises(ValueError):
                baselines.require_ladder({**scores, k: dict(iou48=scores[k]["iou48"] + 0.0051)})
        scores.pop("nearest")
        with self.assertRaises(ValueError):
            baselines.require_ladder(scores)

    def test_translation_invariance_and_bad_points(self):
        points = np.arange(150).reshape(-1, 3)
        np.testing.assert_allclose(
            baselines.spans(dict(points_mm=points)),
            baselines.spans(dict(points_mm=points + [17, 2, -45])),
        )
        with self.assertRaises(ValueError):
            baselines.spans(dict(points_mm=points * np.nan))

    def test_ties_and_failures_stay_in_denominator(self):
        curve = baselines.risk_curve([1, 0, 1], [True, False, False], 4)
        self.assertEqual([r["acted"] for r in curve], [0, 2, 3])
        self.assertIsNone(curve[0]["risk"])
        self.assertEqual(curve[1]["risk"], 0.5)
        self.assertEqual(curve[-1]["coverage"], 0.75)
        self.assertAlmostEqual(curve[-1]["risk"], 2 / 3)
        self.assertEqual(baselines.risk_curve([], [], 2)[0]["coverage"], 0)
        with self.assertRaises(ValueError):
            baselines.risk_curve([np.nan], [True], 1)

    def test_legacy_replay_requires_opt_in(self):
        with self.assertRaises(ValueError):
            baselines.run(None, [], 1, False)

    def test_conditional_errors_and_abstentions(self):
        observation = dict(
            confidence=0.4,
            held=True,
            errors=dict(radius_mm=0.1, height_mm=0.01),
            genus=True,
            layout=True,
            lobes=False,
            iou48=0.8,
        )
        complete = dict.fromkeys(baselines.RUNGS, observation)
        failed = dict(complete, network=None)
        report = baselines.aggregate([[complete, failed]])
        network = report["rungs"]["network"]
        self.assertEqual(network["layout"], 0.5)
        self.assertEqual(network["mae"]["radius_mm"]["measured"], 1)
        self.assertEqual(network["curves"]["guarded"]["layout"][-1]["acted"], 0)
        self.assertEqual(network["curves"]["all"]["layout"][-1]["coverage"], 0.5)
        self.assertIsNone(report["network_minus_control"]["box"]["height_mm"]["interval"])
