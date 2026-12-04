"""Independent operation prompts and downstream evaluation invariants."""

from copy import deepcopy
import unittest

from cadbench import bench2 as b, general, unified_geometry as geom


class Benchmark(unittest.TestCase):
    def test_cases(self):
        rows = list(b.bench2_cases.operations())
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({r["prompt"] for r in rows}), 32)
        kinds = set()
        for r in rows:
            target = r["request"]
            geom.compile_graph(target)
            kinds.update(f["kind"] for f in target["features"])
            values = [v for _, m in general.fragments(r["prompt"]) for _, v in m]
            self.assertEqual(values, [target["parameters"][k] for k in r["bindings"]])
        self.assertEqual(kinds, set(geom.SIZES))
        links = list(b.links())
        self.assertEqual(len(links), 32)
        self.assertEqual(len({r["prompt"] for r in links}), 32)

    def test_cache_preserves_mention_order(self):
        a = dict(request={"features": []}, bindings=[dict(parameter="a"), dict(parameter="b")])
        changed = deepcopy(a)
        changed["bindings"].reverse()
        self.assertNotEqual(b.frame_eval.signature(a), b.frame_eval.signature(changed))
        saved = {b.frame_eval.signature(a): dict(nominal=True, all_states=False)}
        row = dict(predictions={"gen1": a, "strict": {"error": "rejected"}})
        out = b.historical(row, saved)
        self.assertEqual(out["reused"], ["gen1"])
        self.assertFalse(out["scores"]["gen1"]["all_states"])
        self.assertFalse(out["scores"]["strict"]["nominal"])

    def test_nominal_is_insufficient_after_binding_swap(self):
        src = next(b.bench2_cases.operations())
        target = src["request"]
        exact = dict(
            request=target | dict(edits=[]),
            bindings=[dict(parameter=k) for k in src["bindings"]],
        )
        swapped = deepcopy(exact)
        bindings = swapped["bindings"]
        bindings[0], bindings[1] = bindings[1], bindings[0]
        case = dict(
            id=src["id"],
            suite="operations",
            source=src,
            target=target,
            predictions=dict(original=exact, swapped=swapped),
        )
        scores = b.group_score([case])[0]["scores"]
        self.assertTrue(scores["original"]["all_states"])
        self.assertTrue(scores["swapped"]["nominal"])
        self.assertFalse(scores["swapped"]["all_states"])

    def test_refusal_metric(self):
        r = b.negative(
            dict(
                states=0,
                predictions=dict(
                    gen1=dict(request={}),
                    strict=dict(error="rejected"),
                    hybrid=dict(error="rejected"),
                ),
            )
        )
        s = b.stats([r])
        self.assertEqual(s["gen1"]["pass"], 0)
        self.assertEqual(s["strict"]["gains"], 1)
        self.assertEqual(s["hybrid"]["routes"], {"rejected": 1})

    def test_program_replay(self):
        pred = {"generated": [dict(confidence=0.99, tokens=["a"])], "program": ["b"]}
        changed = deepcopy(pred)
        changed["generated"][0]["confidence"] += 1e-7
        self.assertEqual(b.decisions(pred), b.decisions(changed))
        changed["program"] = ["c"]
        self.assertNotEqual(b.decisions(pred), b.decisions(changed))
