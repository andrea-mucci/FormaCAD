import tempfile
import unittest
from pathlib import Path

import numpy as np

from formacad.data import compound_examples, visibility
from formacad.eval import visibility as study
from formacad.eval.baselines import RUNGS
from formacad.kernel import compound_stock


class Visibility(unittest.TestCase):
    def test_frozen_disjoint_designs_with_separate_streams(self):
        self.assertEqual(visibility.panel(), visibility.PANEL)
        for split, count in visibility.COUNTS.items():
            for index in (-1, count, True):
                with self.assertRaises(ValueError):
                    visibility.seed(split, index)
        with self.assertRaises(ValueError):
            study.expanded(None, "test", None)

    def test_paired_band_removes_returns_in_one_view_and_zeroes_hidden_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            visibility.write((root, "train", 0))
            _, arms = visibility.load(root, "train", 0)
            obs, partial = arms.values()
            again = visibility.partial(obs, visibility.seed("train", 0))
            changed = []
            for prefix in ("", "negative_"):
                mask, depth = prefix + "mask", prefix + "depth_mm"
                self.assertFalse((partial[mask] & ~obs[mask]).any())
                self.assertTrue((partial[depth][~partial[mask]] == 0).all())
                self.assertTrue(
                    np.array_equal(partial[depth][partial[mask]], obs[depth][partial[mask]])
                )
                self.assertTrue(np.array_equal(partial[depth], again[depth]))
                changed.extend(np.where((obs[mask] != partial[mask]).any(axis=(1, 2)))[0])
            self.assertEqual(changed, [2])
            self.assertEqual(set(partial), set(compound_examples.FIELDS))
            with self.assertRaises(FileExistsError):
                visibility.write((root, "train", 0))

    def test_training_permutation_handles_three_cycle_and_rejects_misses(self):
        program = visibility.recipe("train", 1)
        cuts = sorted(compound_stock.cuts(program), key=lambda c: c[0])
        xy = np.array([cut[:2] for cut in cuts])
        truth = compound_examples.signature(program)
        self.assertEqual(
            study.labels_at_regions(program, xy[[2, 0, 1]]), [truth[2], truth[0], truth[1]]
        )
        for wrong in (xy[:2], xy + 4, xy[[0, 0, 2]]):
            self.assertIsNone(study.labels_at_regions(program, wrong))

    def test_wrong_position_counts_as_issued_error_even_with_correct_labels(self):
        truth = (1, 2)
        issued = [dict.fromkeys(RUNGS, (truth, 0.95))] * 2
        failed = [dict.fromkeys(RUNGS)] * 2
        miss = (truth, issued, failed)
        good = (truth, issued, issued)
        scores = study.score([miss, good])
        for row in scores["rungs"].values():
            self.assertEqual(row["missing"], 0)
            self.assertEqual(row["unavailable_or_unmatched"] * 2, row["attempts"])
            self.assertEqual(row["curve"][-1]["coverage"], 1)
            self.assertEqual(row["curve"][-1]["risk"], 0.5)
        for delta in study.paired([miss], [good]).values():
            self.assertEqual(delta, dict(mean=1, low=1, high=1))
        with self.assertRaises(ValueError):
            study.paired([miss], [])
