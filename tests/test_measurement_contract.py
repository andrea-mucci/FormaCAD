import unittest

from formacad.eval import language, report


class MeasurementContract(unittest.TestCase):
    def test_retired_and_training_phrases_are_excluded(self):
        with self.assertRaises(ValueError):
            language.evaluate(None)
        language.validate()
        stats = language.vocabulary(language.PROBE)
        self.assertEqual((stats["vocabulary"], stats["unknown"], stats["tokens"]), (34, 22, 87))
        self.assertEqual(stats["phrase_oov"], 0.5)

    def test_ask_stays_in_denominator(self):
        curve = language.curve([(-1, False), (0.95, True), (0.95, False)])
        self.assertEqual(curve[0]["coverage"], 2 / 3)
        self.assertEqual(curve[0]["risk"], 0.5)
        self.assertIsNone(curve[-1]["risk"])

    def test_no_incomplete_ladder(self):
        rows = dict.fromkeys(report.RUNGS, 1)
        self.assertEqual(len(report.table(rows, ["value"], lambda r: [str(r)]).splitlines()), 8)
        for key in report.RUNGS:
            with self.assertRaises(ValueError):
                report.table(
                    {k: v for k, v in rows.items() if k != key}, ["value"], lambda r: [str(r)]
                )
        with self.assertRaises(ValueError):
            report.number("private")

    def test_future_comparison_tables_keep_controls(self):
        """Protect generation summaries as well as the reusable renderer."""
        from pathlib import Path
        import re

        root = Path(__file__).resolve().parents[1]
        for path in root.glob("GEN*.md"):
            match = re.fullmatch(r"GEN(\d+)", path.stem)
            if not match or int(match[1]) < 43:
                continue
            tables = re.findall(r"(?:^\|.*\n?)+", path.read_text(), flags=re.MULTILINE)
            for block in tables:
                lines = block.splitlines()
                if not re.search(r"rung|estimate|MAE|IoU|topology|coverage|risk", lines[0], re.I):
                    continue
                with self.subTest(report=path.name, header=lines[0]):
                    self.assertEqual(
                        [row.split("|")[1].strip()[0] for row in lines[2:]], list("abcdef")
                    )

    def test_report_preserves_ties_and_rejects_unlabelled_runs(self):
        points = [dict(coverage=0, risk=None), dict(coverage=0.6, risk=0.25)]
        self.assertEqual(report.operating(points), ["0.0000 / —", "0.0000 / —", "0.6000 / 0.2500"])
        rungs = {k: dict(iou48={"median": 0.407, "box": 0.671}.get(k, 0)) for k in report.RUNGS}
        with self.assertRaisesRegex(ValueError, "feature disclosure"):
            report.render(
                dict(rungs=rungs, legacy_priors=False), dict(aggregate=rungs), dict(rungs=rungs)
            )
