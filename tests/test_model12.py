from itertools import permutations
import json
from pathlib import Path
from random import Random
import unittest

import torch

from cadbench import (
    model9,
    model11,
    model12 as model,
    model12_audit,
    model12_data as data,
    scaling12,
    scaling12_language,
    scaling12_repeats,
)

OUT = Path(__file__).resolve().parents[1] / "results/gen12"
PART = (
    "Plate 288 x 80 x 12 mm. Hole X -112 Y 7 diameter 9. "
    "Window X -80 Y 4 length 18 width 12. Pocket X -48 Y 2 diameter 15 depth 3. "
    "Boss X -16 Y same as feature 2 diameter 14 height 4. "
    "Hole X 16 Y opposite of feature 4 diameter 12. "
    "Boss X 48 Y same as feature 5 diameter same as feature 5 height same as feature 4. "
    "Pocket X 80 Y same as feature 6 diameter 16 depth same as feature 3. "
    "Hole X 112 Y opposite of the seventh diameter same as feature 7."
)


class LongReader(unittest.TestCase):
    def test_eighth_feature(self):
        for path in (model.SMALL, model.WEIGHTS):
            prediction = model.predict(PART, path)
            request = prediction["request"]
            self.assertEqual(model.replay(prediction), request)
            self.assertEqual(len(request["features"]), 8)
            self.assertEqual(request["relations"]["f8_y"], dict(source="f7_y", scale=-1, offset=0))
            self.assertEqual(request["relations"]["f8_diameter"]["source"], "f7_diameter")
            points = prediction["trace"]["pointers"]["f8_y"]
            self.assertEqual((points["owner"], points["source"]), (8, 7))
            self.assertEqual(len(points["owners"]), 9)
            span = prediction["trace"]["evidence"]["f8_y"]["link"]
            self.assertEqual(PART[slice(*span)], "opposite of the seventh")
            with self.assertRaises(ValueError):
                model11.replay(prediction)

    def test_refusals(self):
        for text in (
            PART.replace("feature 7", "feature 9"),
            PART.replace("the seventh", "the eighth"),
            PART.replace("depth 3", "depth unknown"),
            PART.replace("height 4", "height 4 or 6"),
            PART.replace("diameter same as feature 7", ""),
            PART + " Hole X 132 Y 0 diameter 6.",
            "Plate hole hole hole hole",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                model.predict(text, model.SMALL)
        with self.assertRaises(ValueError):
            model.predict(PART, model11.SMALL)

    def test_assignment_margin(self):
        rng = Random(17)
        for n in range(1, 9):
            slots = sorted(rng.sample(range(9), n))
            # Integer scores deliberately introduce ties.
            scores = [[rng.randrange(-3, 4) for _ in range(9)] for _ in range(n)]
            expected = sorted(
                (
                    (sum(scores[i][k] for i, k in enumerate(order)), order)
                    for order in permutations(slots)
                ),
                reverse=True,
            )[:2]
            self.assertEqual(model9._best_two(torch.tensor(scores), slots), expected)

    def test_labels(self):
        rng = Random(27)
        for n in range(4, 9):
            for style in ("varied", "deferred"):
                row = data.render(rng, ["pocket"] * n, style=style)
                model12_audit.check_labels(row)
                row["spans"]["f1_x"]["unit"] = [0, 1]
                with self.assertRaises(ValueError):
                    model12_audit.check_labels(row)

    def test_published_results(self):
        report = json.loads((OUT / "scaling.json").read_text())
        audit = json.loads((OUT / "corpus12.json").read_text())
        self.assertEqual(report["training_sha256"], audit["training_sha256"])
        self.assertEqual(audit["passed"], data.COUNT)
        self.assertEqual(audit["failures"], [])
        self.assertEqual(report["totals"], scaling12.summarize(report["rows"]))
        self.assertEqual(report["totals"]["all"]["n"], 240)
        self.assertEqual(report["totals"]["all"]["layouts"], 120)
        for a, b in zip(report["rows"][::2], report["rows"][1::2], strict=True):
            self.assertEqual(a["request"], b["request"])
            self.assertTrue(a["edit"])
            self.assertEqual(a["edit"], b["edit"])
            self.assertEqual(b["style"], "rewrite")
            self.assertNotEqual(a["text"], b["text"])
        for name, path in scaling12.SIZES.items():
            item = report["checkpoints"][name]
            self.assertEqual(item["sha256"], scaling12.digest(path))
            self.assertEqual(
                item["parameters"], sum(p.numel() for p in model.load(path)[0].parameters())
            )
            for i in range(0, len(report["rows"]), 24):
                for row in report["rows"][i : i + 2]:
                    for constrained in (True, False):
                        key = name if constrained else name + "_raw"
                        self.assertEqual(
                            scaling12.evaluate(row, model, path, constrained), row["scores"][key]
                        )

    def test_replicates(self):
        report = json.loads((OUT / "scaling_repeats.json").read_text())
        self.assertEqual(report["primary_sha256"], scaling12.digest(OUT / "scaling.json"))
        base = json.loads((OUT / "scaling.json").read_text())
        self.assertEqual(tuple(r["seed"] for r in report["repeats"]), scaling12_repeats.SEEDS)
        for run in report["repeats"]:
            rows = [
                task | dict(scores=scores)
                for task, scores in zip(base["rows"], run["scores"], strict=True)
            ]
            self.assertEqual(run["totals"], scaling12.summarize(rows))

    def test_wording_swap(self):
        report = json.loads((OUT / "scaling_language.json").read_text())
        self.assertEqual(report["primary_sha256"], scaling12.digest(OUT / "scaling.json"))
        self.assertEqual(report["totals"], scaling12_language.summarize(report["rows"]))
        rows = json.loads((OUT / "scaling.json").read_text())["rows"]
        for a, b, pair in zip(rows[::2], rows[1::2], report["rows"], strict=True):
            variants = scaling12_language.variants(a, b)
            self.assertEqual(len(set(variants.values())), 4)
            for size in scaling12.SIZES:
                self.assertEqual(pair["original"][size], a["scores"][size])
                self.assertEqual(pair["both"][size], b["scores"][size])
