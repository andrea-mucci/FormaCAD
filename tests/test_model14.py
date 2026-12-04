import json
from random import Random
import unittest

from cadbench import model12_data, model13, model14, model14_train, scaling12, scaling14


class OrderReader(unittest.TestCase):
    def test_postfix_is_distinct_and_offsets_survive(self):
        text = "Plate 8 mm thick, 110 mm wide, 70 mm deep. Hole 2 for X, Y 5, 7 across."
        tokens = model14.scan(text)
        self.assertEqual(
            [text[t.start : t.end] for t in tokens if t.word.startswith("after_")],
            ["thick", "wide", "deep", "X", "across"],
        )
        self.assertIn("after_x", [t.word for t in tokens])
        self.assertIn("y", [t.word for t in tokens])
        self.assertEqual(model13.bindings(tokens), model13.bindings(model13.scan(text)))

    def test_word_and_mask_are_distinct(self):
        _, vocab = model14.load()
        self.assertGreater(vocab["<word>"], 1)
        self.assertEqual(model14.scan("fabricate a plate 10 mm thick")[0].word, "<word>")
        with self.assertRaisesRegex(ValueError, "Gen-14"):
            model14.load(model13.WEIGHTS)

    def test_shuffle_replays_annotations(self):
        r = Random(1490)
        q = model12_data.render(r)["request"]
        for _ in range(10):
            row = model14_train.render(q, r)
            self.assertEqual(model14.validate_labels(row), row["spans"])

    def test_earlier_reordered_example_and_controls(self):
        row = next(x for x in scaling14.previous() if x["suite"] == "previous_new_reordered")
        a = model14.predict(row["text"])
        self.assertEqual(a["request"], row["request"])
        self.assertEqual(model14.replay(a), a["request"])
        self.assertEqual(a["route"], "model14")
        span = a["trace"]["evidence"]["thickness"]["value"]
        self.assertEqual(int(row["text"][slice(*span)]), row["request"]["parameters"]["thickness"])
        for invalid in [
            row["text"].replace("thick", "wide", 1),
            row["text"].replace(" mm ", " mm cm ", 1),
            row["text"] + " Add a groove.",
        ]:
            with self.assertRaises(ValueError):
                model14.predict(invalid)

    def test_published_scores(self):
        report = json.loads((scaling14.INPUT.parent / "language.json").read_text())
        self.assertEqual(report["inputs_sha256"], scaling12.digest(scaling14.INPUT))
        for _, path, _ in scaling14.READERS.values():
            self.assertEqual(report["weights"][path.name], scaling12.digest(path))
        self.assertEqual(report["training"]["n"], 4096)
        self.assertEqual(len(report["edits"]), 30)
        self.assertEqual(report["stability"], scaling14.stability(report["rows"]))
        groups = {}
        for row in json.loads(scaling14.INPUT.read_text()):
            if row["suite"].startswith("order_"):
                groups.setdefault(row["pair"], []).append(row)
        self.assertEqual(len(groups), 30)
        for group in groups.values():
            self.assertEqual(len(group), 6)
            self.assertEqual(len({row["text"].split(". ", 1)[1] for row in group}), 1)
            self.assertTrue(all(row["request"] == group[0]["request"] for row in group))

    def test_exploratory_prose_is_separate(self):
        report = json.loads((scaling14.INPUT.parent / "language_prose.json").read_text())
        self.assertEqual(report["inputs_sha256"], scaling12.digest(scaling14.INPUT))
        self.assertEqual(report["weights_sha256"], scaling12.digest(model14.WEIGHTS))
        self.assertEqual(report["totals"]["keep_first_following"], {"refused": 30})
        self.assertEqual(report["totals"]["omit_first_matching"], {"exact": 28, "refused": 2})
