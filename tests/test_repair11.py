from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadbench import chat11, dialog11, model11_data, repair11, repair11_eval

OUT = Path(__file__).resolve().parents[1] / "results/gen11"


class Corrections(unittest.TestCase):
    def test_review_and_replay(self):
        state = dialog11.start(model11_data.target())
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            messages = []
            commands = iter(
                [
                    "/rank pocket depth",
                    "Set pocket depth to 10 mm",
                    "/fit 2 0.5",
                    "/apply 0",
                    "/apply 1",
                    "/save",
                    "/quit",
                ]
            )
            final = chat11.run(state, root, lambda _: next(commands), messages.append)
            self.assertTrue(any(s.startswith("neural · ") for s in messages))
            self.assertEqual([r["status"] for r in final["history"]], ["refused", "applied"])
            self.assertEqual(final["request"]["parameters"]["f3_recess"], 9.5)
            self.assertEqual(dialog11.load(root / "turn-002/session.json"), final)
            self.assertEqual(
                json.loads((root / "turn-002/request.json").read_text()), final["request"]
            )
            self.assertFalse((root / "turn-001/preview").exists())
            self.assertTrue((root / "turn-001/search-1.json").exists())

    def test_invalid_or_stale_search(self):
        start = dialog11.start(model11_data.target())
        with self.assertRaises(ValueError):
            repair11.suggest(start, 2, 1)
        state = dialog11.turn(start, "Set hole X to -73 mm")
        for tol, step in [(2, 0), (1, -1), (1, 2), (200, 1), ("nan", 1), (1, "inf")]:
            with self.assertRaises(ValueError):
                repair11.suggest(state, tol, step)
        report = repair11.suggest(state, 4, 1)
        changed = deepcopy(state)
        changed["request"]["parameters"]["thickness"] = 12
        with self.assertRaisesRegex(ValueError, "conversation changed"):
            repair11.apply(changed, report, 1)
        report["choices"][0]["command"] = "set hole X to -20 mm"
        with self.assertRaisesRegex(ValueError, "Alternatives changed"):
            repair11.apply(state, report, 1)

    def test_never_repair_ambiguity_or_links(self):
        start = dialog11.start(model11_data.target())
        for text in ["Set diameter to 10 mm", "Set window Y to 30 mm", "Link hole Y to window Y"]:
            with self.assertRaises(ValueError):
                repair11.suggest(dialog11.turn(start, text), 3, 1)

    def test_benchmark(self):
        report = repair11_eval.run()
        self.assertEqual(report, json.loads((OUT / "repair.json").read_text()))
        self.assertEqual(report["passed"], report["n"])
        linked = next(r for r in report["rows"] if r["name"] == "linked positions")
        self.assertEqual(len(linked["report"]["choices"][0]["changed_mm"]), 4)
