import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.cli import propose
from formacad.data import programs
from formacad.eval import programs as study
from formacad.kernel import program
from formacad.solvers import program_fit


class ProgramFit(unittest.TestCase):
    def test_generic_fit_keeps_types_and_improves_image_objective(self):
        truth = [["box", 72, 64, 30], ["counterbore", "top", 0, 0, 10, 0, 17, 4], ["move", 3, 4, 5]]
        obs = programs.capture(program.triangles(truth), 120, 0.1)
        start = copy.deepcopy(truth)
        start[0][3] += 4
        fitted, loss = program_fit.refine(start, obs)
        self.assertLess(loss["final"], loss["initial"])
        self.assertLess(abs(fitted[0][3] - 30), 4)
        self.assertEqual(fitted[1][5], 0)
        self.assertEqual(start[0][3], 34)
        self.assertIsNotNone(study.errors(truth, fitted))

    def test_correspondence_patterns_and_refusals(self):
        a = [
            ["box", 80, 70, 24],
            ["through", "top", -20, 0, 8],
            ["through", "top", 20, 0, 12],
            ["move", 0, 0, 0],
        ]
        b = [a[0], a[2], a[1], a[3]]
        self.assertTrue(study.close(study.errors(a, b)))
        self.assertIsNone(study.errors(a, [*a[:2], ["linear", 2, 40, 0], a[-1]]))
        self.assertIsNone(study.errors(a, [*a[:2], ["through", "bottom", 20, 0, 12], a[-1]]))
        edit = dict(field="height", delta_mm=1)
        stats = study.stats(
            [study.score(a, b, edit), study.score(a, None, edit), study.score(a, [], edit)]
        )
        self.assertEqual((stats["complete"], stats["executable"], stats["n"]), (1, 1, 3))

    def test_inspection_draft_only(self):
        code = [["cylinder", 68, 32], ["move", 1, 0, 2]]
        obs = programs.capture(program.triangles(code), 79, 0.1)
        with (
            TemporaryDirectory() as tmp,
            patch.object(propose.network, "load"),
            patch.object(propose.network, "predict", return_value=code),
        ):
            root = Path(tmp)
            np.savez(root / "views.npz", **obs)
            (root / "weights").write_bytes(b"test")
            result = propose.run(root / "views.npz", root / "weights", root / "out")
            self.assertFalse(result["approved"])
            draft = root / "out" / "draft"
            self.assertFalse((draft / "review.step").exists())
            record = json.loads((draft / "proposal.json").read_text())
            self.assertTrue(record["review_required"])
            self.assertEqual(record["raw_network"], code)

    def test_retrieval_rebases_only_placement(self):
        code = [["cylinder", 68, 32], ["move", 1, 0, 2]]
        obs = programs.capture(program.triangles(code), 79, 0.1)
        views = {k: np.stack([v]) for k, v in obs.items()}
        query = dict(obs, center_mm=obs["center_mm"] + 10)
        with patch.object(programs, "shards", return_value=[([code], views)]):
            self.assertEqual(study.nearest(None, 1, [query]), [[code[0], ["move", 11, 10, 12]]])
