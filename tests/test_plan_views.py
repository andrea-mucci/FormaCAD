import unittest
from unittest.mock import patch

from formacad.cli import plan_views
from formacad.models.view_request import upper_first


class PlanViews(unittest.TestCase):
    def test_budget_order_and_ties(self):
        signals = [(2, 9), (1, 0), (1, 1), (1, 1)]
        self.assertEqual(upper_first(signals, 1), [0, 0, 1, 0])
        self.assertEqual(upper_first(signals, 3), [2, 0, 1, 1])
        self.assertEqual(upper_first(signals, 0), [0] * 4)
        for bad in (-1, True, 5):
            with self.assertRaises(ValueError):
                upper_first(signals, bad)

    def test_only_requested_replacement_can_reach_screen(self):
        with (
            patch.object(plan_views, "read_observation", side_effect=lambda x: x),
            patch.object(plan_views, "camera_digest", side_effect=lambda x: x),
            patch.object(plan_views.view_request, "evidence", return_value=(2, 1, None)),
            patch.object(plan_views.fiducials, "screen") as screen,
        ):
            self.assertFalse(plan_views.plan(["a", "b"], 1)["approved"])
            for args in ((["a", "a"], 1), (["a", "b"], 1, 2, "new"), (["a"], 1, 0, "new")):
                with self.assertRaises(ValueError):
                    plan_views.plan(*args)
            screen.assert_not_called()
            plan_views.plan(["a", "b"], 1, 1, "new")
            screen.assert_called_once_with("a", "new", 2, None)

    def test_chain_counts_unchanged_cases_once_per_condition(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from formacad.eval import review_chain

        arms = dict.fromkeys(review_chain.occlusion.CONDITIONS, [None])
        with (
            TemporaryDirectory() as tmp,
            patch.object(review_chain.occlusion, "COUNT", 2),
            patch.object(review_chain.occlusion, "verify"),
            patch.object(review_chain.occlusion, "load", return_value=(None, arms)),
            patch.object(review_chain.view_request, "evidence"),
            patch.object(review_chain.view_request, "upper_first", return_value=[0, 1]),
            patch.object(
                review_chain, "trial", side_effect=["reopened"] + ["preview_refused"] * 4
            ) as trial,
        ):
            result = review_chain.run(None, Path(tmp) / "study")
        self.assertEqual(trial.call_count, 5)
        for row in result["counts"].values():
            self.assertEqual(row, dict(reopened=1, preview_refused=1))
