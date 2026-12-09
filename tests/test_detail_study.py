import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from formacad.eval import detail_study as study
from scripts import check_detail, detail_panel


def stats(one=150, tiny=35, overall=400, train=400, types=200):
    result = {}
    for panel, total in (("dev", overall), ("train", train)):
        result[panel] = dict(
            n=1000, exact=total, type_n=250, type=types, **{"<8": tiny, "<8_n": 50}
        )
        for b in study.BINS:
            result[panel + "/" + b] = dict(n=250, exact=one if b == "1" else 0)
    return result


class DetailStudy(unittest.TestCase):
    def test_exact_boundaries_and_ties(self):
        arms = dict(A8=stats(), A16=stats(155, 35), AR=stats(149, 49))
        self.assertEqual(study.winner(arms), "A8")
        arms["A16"] = stats(155, 36)
        self.assertEqual(study.winner(arms), "A16")
        choice = study.select(arms, stats(overall=440, train=540), "A16")
        self.assertEqual(choice, dict(arm="A16", presentations=2400000, count=96000, merged=True))
        arms["A16"] = stats(155, 36, train=501)
        choice = study.select(arms, stats(overall=439, types=213), "A16")
        self.assertEqual(choice, dict(arm="A16", presentations=600000, count=192000, merged=False))
        with self.assertRaises(ValueError):
            study.select(arms, stats(), "AR")

    def test_missing_cut_is_miss_and_mouth_sets_size(self):
        truth = [["box", 40, 40, 20], ["counterbore", "top", 0, 0, 4, 0, 8, 2], ["move", 0, 0, 0]]
        f = study.features(truth, None, 1)
        self.assertEqual((f["8-16_n"], f["type"], f["rim"], f["count"]), (1, 0, 0, 0))
        self.assertEqual(study.features(truth, truth, 1)["counterbore"], 1)
        self.assertEqual(study.features(truth, truth, 0.25)["32+"], 1)
        self.assertEqual(study.features(truth, truth, 0.5)["16-32"], 1)

    def test_interrupted_case_consumes_attempt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(check_detail, "infer") as predict:
            path = Path(tmp) / "case.json"
            path.with_suffix(".claim").write_text("seal")
            self.assertIsNone(check_detail.once(path, "seal", {})["code"])
            with self.assertRaises(ValueError):
                check_detail.once(path, "different", {})
            predict.assert_not_called()

    def test_independent_panels(self):
        self.assertEqual(detail_panel.START["test"], 30000000)
        indices = [
            detail_panel.START[p] + i
            for split in ("dev", "test")
            for p, i in detail_panel.plan(split)
        ]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertGreaterEqual(min(indices), 30000000)
        self.assertEqual(len(list(detail_panel.plan("test"))), 3112)
        for i in range(11):
            self.assertGreater(len(detail_panel.novel(24 * i)), 0)

    def test_wrong_return_denominator(self):
        row = dict(
            panel="extra", group="example", cuts=1, final=dict(returned=1, geometry=0, geometry3=1)
        )
        totals = study.summarize([row, dict(row, final={})], "final")
        self.assertEqual(totals["extra"]["wrong"], 1)
        self.assertEqual(totals["extra/1"]["returned_geometry3"], 1)
        self.assertEqual(totals["extra/example"]["n"], 2)
