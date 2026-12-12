"""Finer first-pass training, label-free retrieval evidence and continuation bounds."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.eval import resolution
from formacad.models import detail, program
from scripts import aperture_predict as predict, train_decoders, train_detail
from tests.test_aligned_decoder import fixture


class FinerProposals(unittest.TestCase):
    def test_stride_anchors_and_training(self):
        model = detail.create("T1")
        pixels, values, hints, _, labels = fixture()
        anchors = detail.anchors(values, model.side)
        self.assertEqual(model.image[10].stride, (1, 1))
        self.assertEqual(anchors.shape, (2, 6 * 256, 2))
        self.assertEqual(model.sides.shape, (6 * 256,))
        self.assertAlmostEqual(float(anchors[0, 1, 0] - anchors[0, 0, 0]), 0.5)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_811_191)
        loss = program.loss(model, pixels, values, hints, anchors, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.grid.grad.abs().sum()), 0)
        self.assertEqual(model.rounds, 1)

    def test_ranking_same_forward_and_legacy_decode(self):
        model = detail.create("T1").eval()
        pixels, bank, hints, anchors, _ = fixture()
        inputs = [x[0].numpy() for x in (pixels, bank, hints, anchors)]
        with patch.object(program, "_input", return_value=inputs):
            with patch.object(model, "stages", wraps=model.stages) as stages:
                passes, ranked = detail.predict_with_proposals(model, {})
                self.assertEqual(stages.call_count, 1)
            self.assertEqual(passes, detail.predict_passes(model, {}))
        self.assertEqual(len(passes), 2)
        self.assertEqual(len(set(ranked["cells"])), 12)
        self.assertEqual(ranked["origin_mm"], [1, 2, 3])
        self.assertEqual(ranked["side"], 16)

    def test_one_to_one_recall_minor_span_and_missed_attempts(self):
        truth = [
            ["box", 80, 80, 30],
            ["counterbore", "top", 4, 4, 3, 10, 7, 3],
            ["pocket", "back", 4, -4, 14, 5, 6],
            ["move", 0, 0, 0],
        ]
        # For a Y view, X is the raster row, Z is the column. Offset +8 mm
        # along X moves the expected anchor by one column in top, one row in Y.
        top = 2 * 256 + 8 * 16 + 9
        back = 1 * 256 + 9 * 16 + 7
        proposals = dict(side=16, origin_mm=[8.0, 0, 0], cells=[top, *range(10), back])
        predicted = [truth[0], ["blind", "top", 4, 4, 7, 3], truth[-1]]
        counts = resolution.opening_scores(truth, predicted, truth, 1, proposals)
        self.assertEqual(counts["smallest"], "4-6")
        self.assertEqual(
            counts["bins"]["4-6"],
            dict(n=1, first_found=0, final_found=1, final_right=1, top8=0, top12=1),
        )
        self.assertEqual(
            counts["bins"]["6-8"],
            dict(n=1, first_found=1, final_found=1, final_right=1, top8=1, top12=1),
        )
        missed = resolution.opening_scores(truth, None, None, 1, None)
        self.assertEqual(
            missed["bins"]["6-8"],
            dict(n=1, first_found=0, final_found=0, final_right=0, top8=0, top12=0),
        )
        self.assertEqual(
            resolution.opening_scores([truth[0], truth[-1]], [], [], 1, proposals),
            dict(smallest="no cuts", bins={}),
        )
        self.assertEqual(resolution.opening_scores(None, [], [], 1, None), {})

    def test_continuation_advances_shard_order_and_restarts_at_half_peak(self):
        size, parent, extra = 640, 960, 256
        batches = train_detail.Batches(
            None, None, size, 1, extra, 1, 0, False, earlier_presentations=parent
        )
        expected = train_decoders.schedule(size, 1, parent + extra)
        np.testing.assert_array_equal(batches.order, expected[parent // 64 + 1 :])
        self.assertEqual(batches.entropy[-1], parent)
        self.assertEqual(train_detail.cosine_rate(150, 37500, 0.000175), 0.000175)
        self.assertEqual(train_detail.cosine_rate(37500, 37500, 0.000175), 0)


class PredictionBinding(unittest.TestCase):
    def test_interruption_is_counted_and_never_issues_second_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            proof = dict(weights="model", sha="scan", predictor="source")
            predict.synced_claim(folder / "case.claim", predict.detail_panel.binding(proof))
            with patch.object(detail, "predict_with_proposals") as call:
                result = predict.infer_once(folder, "case", proof, None, {})
                self.assertEqual(result["failure"], "interrupted")
                self.assertEqual(predict.infer_once(folder, "case", proof, None, {}), result)
                with self.assertRaises(ValueError):
                    predict.infer_once(folder, "case", {**proof, "sha": "other"}, None, {})
                call.assert_not_called()

    def test_rules_use_mean_and_both_lifts_and_accept_equality(self):
        def stats(exact, found):
            return dict(
                counts=dict(n=1000, exact=exact), bins={"4-6": dict(n=400, first_found=found)}
            )

        base = [stats(600, 280), stats(606, 282), stats(594, 278)]
        self.assertTrue(predict.rules(base, stats(620, 300))["rule8"])
        self.assertFalse(predict.rules(base, stats(619, 300))["rule8"])
        self.assertFalse(predict.rules(base, stats(620, 299))["rule8"])
        self.assertTrue(predict.rules(base, stats(620, 300), stats(620, 280))["rule9"])
        self.assertIsNone(predict.rules(base, stats(620, 300))["rule9"])

    def test_confirmation_requires_prelocked_panel_weights_and_predictor(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(predict.panel, "plan", return_value=[("test", 0)]),
        ):
            root = Path(tmp)
            label = predict.BASE[0]
            (root / "models").mkdir()
            (root / "models" / (label + ".pt")).write_bytes(b"synthetic-checkpoint")
            rows = {"test-0000": "capture"}
            predict.common.freeze(root / "test.json", rows)
            with self.assertRaises(FileNotFoundError):
                predict.authorize(root, "test", label, "cpu")
            lock = dict(
                models={label: predict.common.digest(root / "models" / (label + ".pt"))},
                policies={label: {}},
                panels={"test": predict.detail_panel.binding(rows)},
                predictor=predict.source(),
            )
            predict.common.freeze(root / "selection.json", lock)
            self.assertEqual(predict.authorize(root, "test", label, "cpu")[0], rows)
            (root / "models" / (label + ".pt")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                predict.authorize(root, "test", label, "cpu")


if __name__ == "__main__":
    unittest.main()
