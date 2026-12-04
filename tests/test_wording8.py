"""Pin the Gen-8 wording split and distinguish abstention, wrong returns and verified edits."""

from collections import Counter
from unittest import TestCase
from unittest.mock import Mock

from cadbench import wording8 as w


class Wording8(TestCase):
    def test_fixture(self):
        rows = list(w.inputs())
        self.assertEqual(len({r["text"] for r in rows}), 186)
        fresh = list(w.fresh())
        self.assertEqual(
            Counter(r["suite"] for r in fresh),
            dict(fresh_prose=8, fresh_compact=8, fresh_mixed=8, fresh_control=16),
        )
        self.assertEqual(
            {r["reason"] for r in fresh if r["request"] is None},
            {"conflict", "missing", "reference", "geometry", "negation"},
        )
        for r in fresh:
            if r["suite"] != "fresh_prose":
                continue
            target = r["request"]
            edit = w.edits(target)
            refs = [w.oracle(target, e) for e in ({}, edit)]
            p = Mock()
            p.inspect.return_value = dict(request=target, clarification=None, route="test")
            result = w.score(p, r["text"], target, edit, refs)
            self.assertEqual(result["outcome"], "verified")
            self.assertTrue(result["nominal"] and result["edited"])

    def test_blocking_choice_distinct_from_wrong_answer(self):
        p = Mock()
        p.inspect.side_effect = ValueError("missing")
        self.assertEqual(
            w.score(p, "?", None, None, None), dict(outcome="refused", ok=True, error="missing")
        )
        p.inspect.side_effect = None
        p.inspect.return_value = dict(route="test", request={}, clarification="Which size?")
        self.assertTrue(w.score(p, "?", None, None, None)["ok"])
        self.assertFalse(w.score(p, "?", {}, None, None)["ok"])
        p.inspect.return_value["clarification"] = None
        wrong = w.score(p, "?", None, None, None)
        self.assertEqual(wrong["outcome"], "wrong_direct")
        self.assertFalse(wrong["ok"])

    def test_equal_initial_shape_does_not_prove_link(self):
        target = next(r["request"] for r in w.fresh() if r["layout"] == 3)
        alternate = target | {
            "relations": {k: v for k, v in target["relations"].items() if k != "f2_diameter"},
            "parameters": target["parameters"] | dict(f2_diameter=11),
        }
        p = Mock()
        p.inspect.return_value = dict(request=alternate, clarification=None, route="test")
        result = w.score(p, "?", target, w.edits(target), [w.oracle(target, {})])
        self.assertTrue(result["nominal"])
        self.assertEqual(result["outcome"], "wrong_direct")
        self.assertNotIn("edited", result)

    def test_pair_requires_original_success(self):
        base = dict(suite="fresh_prose", layout=1, request={"valid": True})
        control = dict(suite="fresh_control", layout=1, request=None, style="prose")
        for version in w.VERSIONS:
            base[version] = dict(ok=version != "gen7")
            control[version] = dict(ok=version != "isolated")
        result = w.paired_controls([base, control])
        self.assertEqual([result[v]["both_passed"] for v in w.VERSIONS], [0, 1, 0])
