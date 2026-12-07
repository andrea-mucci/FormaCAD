import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from formacad.cli.request_view import recommend
from formacad.data import recapture
from formacad.eval import recapture as study
from formacad.eval.baselines import RUNGS
from formacad.models import view_request


class Recapture(unittest.TestCase):
    def test_frozen_panel_and_training_boundary(self):
        self.assertEqual(recapture.panel(), recapture.PANEL)
        for split, count in recapture.COUNTS.items():
            for index in (-1, True, count):
                with self.assertRaises(ValueError):
                    recapture.seed(split, index)
        with self.assertRaises(ValueError):
            study.supervise(None, "test")

    def test_retake_changes_one_image_with_fresh_noise_and_no_target_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            recapture.write((root, "train", 12))
            _, (base, positive, negative) = recapture.load(root, "train", 12)
            for prefix, other, updated in (
                ("", "negative_", positive),
                ("negative_", "", negative),
            ):
                for field in ("mask", "depth_mm"):
                    np.testing.assert_array_equal(base[other + field], updated[other + field])
                    np.testing.assert_array_equal(
                        base[prefix + field][:2], updated[prefix + field][:2]
                    )
                common = base[prefix + "mask"][2] & updated[prefix + "mask"][2]
                self.assertGreater(
                    np.std(
                        (base[prefix + "depth_mm"][2] - updated[prefix + "depth_mm"][2])[common]
                    ),
                    0.05,
                )
            choice, severity, signal = view_request.evidence(base)
            self.assertIn(choice, (1, 2))
            self.assertGreater(severity, 0)
            self.assertEqual(signal.shape, (view_request.WIDTH,))
            with self.assertRaises(ValueError):
                recapture.replace_view(base, "", np.ones((64, 64)), np.zeros((64, 64), bool))
            path = root / "request.pt"
            torch.save(
                dict(release="bound", threshold=0.0, weights=view_request.model().state_dict()),
                path,
            )
            digest = root / "digest"
            digest.write_text("bound")
            result = recommend(base, path, digest)
            self.assertFalse(result["approved"])
            self.assertTrue(result["manual_review_required"])
            digest.write_text("wrong")
            with self.assertRaises(ValueError):
                recommend(base, path, digest)

    def test_comparator_matches_request_count_without_targets(self):
        signals = [
            (i % 2 + 1, float(i), np.full(view_request.WIDTH, 3 - i, dtype=np.float32))
            for i in range(4)
        ]
        net = torch.nn.Linear(view_request.WIDTH, 1, bias=False)
        with torch.no_grad():
            net.weight.fill_(1 / view_request.WIDTH)
        arms = study.policies(signals, net, 1.5)
        self.assertEqual(arms["learned"], [1, 2, 0, 0])
        self.assertEqual(arms["severity"], [0, 0, 1, 2])
        self.assertEqual(arms["any_band"], [0, 2, 1, 2])

    def test_spatial_count_independent_of_modal_signature_and_losses_retained(self):
        truth = (0, 1)
        matches = dict.fromkeys(RUNGS, (truth, 1.0))
        matches["median"] = None
        good = (truth, [matches] * 2, [matches] * 2)
        miss = (truth, [matches] * 2, [dict.fromkeys(RUNGS)] * 2)
        arms = study.summarize(
            dict(initial=[good, miss], severity=[miss, good]), dict(initial=[0, 0], severity=[1, 2])
        )
        self.assertEqual(arms["initial"]["spatial_matches"], 1)
        self.assertEqual(arms["severity"]["changes"]["network"], dict(recovered=2, lost=2))
