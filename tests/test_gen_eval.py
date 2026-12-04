import unittest
from collections import Counter
from copy import deepcopy

from cadbench import gen_eval as ev


class GenEvaluation(unittest.TestCase):
    def test_frozen_language_counts_and_targets(self):
        rows = list(ev.language_cases())
        self.assertEqual(len({r["id"] for r in rows}), 240)
        self.assertEqual(
            Counter(r["group"] for r in rows),
            dict(
                original=16,
                stock_last=16,
                mixed_units=16,
                paraphrase=16,
                independent=32,
                fresh=48,
                fresh_links=48,
                fresh_selector=48,
            ),
        )
        self.assertEqual(len(list(ev.negatives())), 10)
        for layout in {r["layout"] for r in rows}:
            targets = [r["target"] for r in rows if r["layout"] == layout]
            self.assertEqual(len(targets), 15)
            self.assertTrue(all(t == targets[0] for t in targets))

    def test_edit_catches_frozen_dimension(self):
        r = next(ev.language_cases())
        target = r["target"]
        nominal = deepcopy(target) | dict(edits=[])
        frozen = deepcopy(nominal)
        frozen["features"][3]["diameter"] = "separate"
        frozen["parameters"]["separate"] = 6
        r["predictions"] = dict(
            context=dict(request=nominal), gen=dict(request=frozen), symbolic=dict(error="rejected")
        )
        scores = ev.score_language([r])[0]["scores"]
        self.assertTrue(scores["context"]["all_states"])
        self.assertEqual(len(scores["context"]["states"]), 4)
        self.assertTrue(scores["gen"]["nominal"])
        self.assertFalse(scores["gen"]["all_states"])
        self.assertNotEqual(scores["gen"]["states"][1], "pass")
        self.assertFalse(scores["symbolic"]["nominal"])

    def test_cache_needs_same_target_request_and_binding(self):
        row = dict(id="one", prompt="one", request=dict(features=[], edits=[{"x": 1}]))
        a = dict(request=dict(features=[], edits=[]), bindings=[dict(parameter="x")])
        predictions = {m: deepcopy(a) for m in ev.HISTORY}
        baseline = ev.old.metadata("old", row) | dict(
            predictions=dict(context=a, symbolic=a),
            scores={m: dict(nominal=True, all_states=True) for m in ("context", "symbolic")},
        )
        task = ("old", row, predictions)
        self.assertTrue(ev.cache(task, baseline)["scores"]["gen"]["all_states"])
        predictions["gen"]["bindings"][0]["parameter"] = "y"
        self.assertIsNone(ev.cache(task, baseline))
        predictions["gen"] = deepcopy(a)
        predictions["gen"]["request"]["features"].append({})
        self.assertIsNone(ev.cache(task, baseline))
        with self.assertRaisesRegex(ValueError, "target changed"):
            ev.cache(task, baseline | dict(target={}))

    def test_exclusion_hashes_and_generated_replay(self):
        self.assertEqual(ev.exclusions(), (ev.OUT / "exclude.txt").read_text())
        a = dict(generated=[dict(tokens=["a"], confidence=0.7)])
        b = deepcopy(a)
        b["generated"][0]["confidence"] += 1e-7
        self.assertEqual(ev.decision(a), ev.decision(b))
        b["generated"][0]["tokens"] = ["b"]
        self.assertNotEqual(ev.decision(a), ev.decision(b))

    def test_replay_catches_changed_prediction(self):
        row = next(ev.language_cases())
        row["predictions"] = dict(gen=dict(request=deepcopy(row["target"])))
        ev.verify_predictions([row], [deepcopy(row)])
        altered = deepcopy(row)
        altered["predictions"]["gen"]["request"]["features"][-1]["parent"] = 3
        with self.assertRaisesRegex(ValueError, "Changed prediction"):
            ev.verify_predictions([row], [altered])
