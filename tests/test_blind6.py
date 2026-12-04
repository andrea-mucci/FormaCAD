from collections import Counter
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from cadbench import blind6


class IndependentWording(unittest.TestCase):
    def test_frozen_inputs_and_saved_counts(self):
        inputs = blind6.inputs()
        self.assertEqual(len({r["prompt"] for r in inputs}), 24)
        report = json.loads(
            (Path(__file__).resolve().parents[1] / "results/gen6/blind6.json").read_text()
        )
        self.assertEqual(report["input_sha256"], blind6.DIGEST)
        self.assertEqual(report["totals"]["n"], Counter(r["task"] for r in inputs))
        for r, row in zip(inputs, report["cases"], strict=True):
            self.assertEqual(r, {k: row[k] for k in r})
            for name in ("gen5", "strict", "gen6"):
                a = row[name]
                if a["ok"] and r["task"] == "ask":
                    self.assertTrue(a["question"]["required"])
                    self.assertEqual(len(set(o["label"] for o in a["question"]["options"])), 2)
                    for ref in row["references"]:
                        self.assertIn(ref, a["alternatives"])
                elif a["ok"] and r["task"] == "explicit":
                    self.assertFalse(a["question"])
                    self.assertEqual(a["selected"], row["references"][0])
                elif a["ok"]:
                    self.assertIn("error", a)
        for name in ("gen5", "strict", "gen6"):
            for task, n in report["totals"][name].items():
                self.assertEqual(
                    n, sum(r[name]["ok"] for r in report["cases"] if r["task"] == task)
                )

    def test_ambiguous_prompt_requires_distinct_visible_choices(self):
        model = Mock()
        case = dict(task="ask", prompt="Two choices")
        refs = [{"x": 1}, {"x": 2}]
        candidates = [dict(id=i, request=r) for i, r in enumerate(refs)]
        options = [dict(id=i, label="same") for i in range(2)]
        model.inspect.return_value = dict(
            route="test",
            request=refs[0],
            candidates=candidates,
            clarification=dict(required=True, options=options),
        )
        self.assertFalse(blind6.evaluate(model, case, refs)["ok"])
        options[1]["label"] = "different"
        self.assertTrue(blind6.evaluate(model, case, refs)["ok"])
        options.pop()
        self.assertFalse(blind6.evaluate(model, case, refs)["ok"])
        model.inspect.side_effect = ValueError("ambiguous")
        self.assertFalse(blind6.evaluate(model, case, refs)["ok"])
