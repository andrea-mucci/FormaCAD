from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

from cadbench import advanced14 as a, affine, advanced14_lookup, advanced14_eval

EXAMPLE = "Plate 150 x 100 x 10 mm. Use a counterbore, 25 mm from left, 20 mm from bottom, 5 mm pilot, 10 mm mouth, 3 mm deep, 3 columns, x spacing 50, 2 rows, y spacing 60. Add a horizontal slot, x 0, y 0, length 30, width 7."


class Advanced(unittest.TestCase):
    def test_live_placement(self):
        item = a.predict(EXAMPLE)
        q = item["request"]
        self.assertEqual(a.replay(item), q)
        p = affine.expand_parameters(
            q, dict(width=160, depth=104, f1_pitch_x=48, f1_pitch_y=58, f1_diameter=6)
        )
        self.assertEqual((p["f6_x"], p["f6_y"], p["f6_diameter"]), (41, 26, 6))
        wrong = deepcopy(item)
        wrong["trace"]["operations"][0]["labels"][2] = "left"
        with self.assertRaises(ValueError):
            a.replay(wrong)

    def test_permutation_and_units(self):
        base = "Plate 90 x 60 x 10 mm. "
        fields = ["bored boss", "x -2 cm", "y 10", "height 6", "bore 5", "diameter 14"]
        first = a.predict(base + ", ".join(fields))
        second = a.predict(base + ", ".join(reversed(fields)))
        self.assertEqual(first["request"], second["request"])
        self.assertEqual(first["request"]["parameters"]["f1_x"], -20)

    def test_refusals(self):
        for before, after in [
            ("3 columns", "3 mm columns"),
            ("x spacing 50", "x spacing 1"),
            ("y spacing 60", "x spacing 60"),
            ("5 mm pilot", "5 mm radius"),
            ("3 mm deep", "12 mm deep"),
            ("20 mm from bottom", "20 mm from bottom left"),
            ("3 columns, ", ""),
            ("x spacing 50", "x spacing 50 or 55"),
        ]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                a.predict(EXAMPLE.replace(before, after))

    def test_report(self):
        report = json.loads(
            (Path(__file__).resolve().parents[1] / "results/gen14/advanced.json").read_text()
        )
        self.assertEqual(report["weights"], hashlib.sha256(a.WEIGHTS.read_bytes()).hexdigest())
        self.assertEqual(report["overlap"], 0)
        self.assertEqual(
            [r["text"] for r in report["rows"]], [r["text"] for r in advanced14_eval.cases()]
        )
        for suite, summary in report["totals"].items():
            rows = [r for r in report["rows"] if r["suite"] == suite]
            self.assertEqual(summary["n"], len(rows))
            for version in ["gen13", "advanced14"]:
                self.assertEqual(
                    summary[version]["passed"], sum(r[version]["passed"] for r in rows)
                )

    def test_lexical_control(self):
        path = Path(__file__).resolve().parents[1] / "results/gen14/advanced_lookup.json"
        self.assertEqual(advanced14_lookup.run(), json.loads(path.read_text()))

    def test_combined_records(self):
        root = Path(__file__).resolve().parents[1]
        folder = root / "results/gen14"
        keys = [(r["pair"], r["suite"]) for r in advanced14_eval.cases()]
        for version in ("before", "combined"):
            report = json.loads((folder / f"advanced_{version}.json").read_text())
            self.assertEqual(keys, [(r["pair"], r["suite"]) for r in report["rows"]])
            for name, digest in report["source"].items():
                path = (root / "cadbench" / name) if name.endswith(".py") else folder / name
                if version == "before" and name == "gen14.py":
                    path = folder / "router_before.txt"
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, name)
            for suite, stats in report["totals"].items():
                group = [r["gen14"] for r in report["rows"] if r["suite"] == suite]
                self.assertEqual(stats["n"], len(group))
                self.assertEqual(stats["passed"], sum(r["passed"] for r in group))
                self.assertEqual(
                    stats["wrong_direct"], sum(r["outcome"] == "wrong_direct" for r in group)
                )
