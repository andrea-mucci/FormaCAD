import unittest
from copy import deepcopy
from cadbench import context_eval as ev


class ContextEvaluationTests(unittest.TestCase):
    def example(self):
        target = dict(
            features=[dict(kind="boss"), dict(kind="boss_pocket", parent=1)],
            edits=[dict(height=10)],
        )
        row = dict(id="a", request=target, prompt="two features", pair="p", relation="tallest")
        result = ev.metadata("context_wording", row)
        result.update(
            predictions={m: dict(request=target, bindings=[]) for m in ev.MODELS},
            scores={m: dict(nominal=True, all_states=True) for m in ev.MODELS},
        )
        return row, result

    def test_paired_failures_and_raw_vs_decoded_links(self):
        _, a = self.example()
        b = deepcopy(a)
        b["id"] = "b"
        b["scores"]["context"]["all_states"] = False
        b["predictions"]["context"]["raw_pointers"] = {"2": 3}
        a["predictions"]["context"]["raw_pointers"] = {"2": 1}
        s = ev.stats([a, b])
        self.assertEqual((s["pairs"], s["states"], s["parents"]), (1, 4, 2))
        self.assertEqual(s["cnn"]["complete_pairs"], 1)
        c = s["context"]
        self.assertEqual((c["complete_pairs"], c["edit_failures"], c["losses"]), (0, 1, 1))
        self.assertEqual(
            (c["pointer_correct"], c["pointer_returned"], c["parent_correct"]), (1, 2, 2)
        )
        self.assertEqual(c["wrong_without_question"], 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            ev.stats([a])

    def test_verify_checks_parameter_bindings_and_pointers(self):
        row, result = self.example()
        tasks = [(result["group"], row, deepcopy(result["predictions"]))]
        ev.verify(tasks, [result])
        for change in (dict(bindings=[dict(parameter="other")]), dict(raw_pointers={"2": 1})):
            changed = deepcopy(result)
            changed["predictions"]["context"].update(change)
            with self.assertRaisesRegex(ValueError, "Changed prediction"):
                ev.verify(tasks, [changed])

    def test_raw_pointer_diagnostic_survives_rejection(self):
        class Reject:
            def inspect(self, prompt):
                raise ValueError("ambiguous cut")

            def pointers(self, prompt):
                return {2: 1}

        self.assertEqual(
            ev.predict(Reject(), "input"), dict(error="ambiguous cut", raw_pointers={"2": 1})
        )

    def test_distinct_refusals_do_not_inherit_shared_error(self):
        row, result = self.example()
        pred = {m: dict(error=m + " refusal") for m in ev.MODELS}
        fresh = ev.finish((result["group"], row, pred), result["scores"])
        for m in ev.MODELS:
            self.assertFalse(fresh["scores"][m]["all_states"])
            self.assertEqual(fresh["scores"][m]["error"], m + " refusal")

    def test_same_solid_with_different_edit_binding_must_be_rebuilt(self):
        a = dict(
            request={"parameters": {"x": 3, "y": 3}},
            bindings=[dict(parameter="x"), dict(parameter="y")],
        )
        b = dict(a, bindings=a["bindings"][::-1])
        self.assertNotEqual(ev.e.signature(a), ev.e.signature(b))
