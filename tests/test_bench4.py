"""Protect paired clarification scoring and geometry reuse boundaries."""

import unittest
from cadbench import bench4 as b, blind3, bench4_control


class Evidence(unittest.TestCase):
    def test_fresh_inputs(self):
        from cadbench import bench4_fresh

        rows = list(bench4_fresh.f.cases())
        self.assertEqual(b.b.fingerprint(rows), bench4_fresh.FROZEN)
        self.assertEqual(len({r["prompt"] for r in rows}), 24)
        self.assertFalse(
            set(r["prompt"] for r in rows) & set(r["prompt"] for r in b.bench4_cases.cases())
        )

    def test_controlled_selection(self):
        report = bench4_control.run()
        self.assertTrue(report["injected"])
        self.assertEqual(sum(x["selection"]["geometry_changed"] for x in report["rows"]), 2)

    def test_questions_require_two_real_alternatives(self):
        row = next(b.bench4_cases.cases())
        candidates = [
            dict(
                id=i,
                request=t | dict(edits=[]),
                bindings=[dict(parameter=k) for k in blind3.names(t)],
            )
            for i, t in enumerate(row["choices"], 1)
        ]
        a = dict(
            clarification=dict(
                question="Which edge?",
                required=True,
                options=[dict(id=1, label="Left"), dict(id=2, label="Right")],
            ),
            candidates=candidates,
        )
        self.assertTrue(b.choices_match(row, a)["all_states"])
        candidates[0]["bindings"].reverse()
        self.assertFalse(b.choices_match(row, a)["all_states"])
        candidates[0] = candidates[1] | dict(id=1)
        self.assertFalse(b.choices_match(row, a)["all_states"])

    def test_probes_frozen_and_distinct(self):
        rows = list(b.bench4_cases.cases())
        self.assertEqual(b.b.fingerprint(rows), b.PROBES)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({r["prompt"] for r in rows}), 16)
        for row in rows:
            if row["group"] == "ask":
                b.reference(row | dict(suite="probes"), None)

    def test_identity_includes_ordered_edits(self):
        a = dict(request=dict(width=2), bindings=[dict(parameter="a"), dict(parameter="b")])
        self.assertNotEqual(
            b.frame_eval.signature(a),
            b.frame_eval.signature(a | dict(bindings=a["bindings"][::-1])),
        )

    def test_alternative_cannot_repair_default(self):
        r = dict(
            predictions=dict(
                gen3=dict(error="reject"),
                gen4=dict(
                    request={}, clarification=dict(required=True), selection=dict(distinct=2)
                ),
            ),
            scores=dict(gen3=dict(all_states=False), gen4=dict(all_states=False)),
            alternatives=[dict(id=2, correct=True)],
            reused=False,
        )
        result = b.stats([r])["gen4"]
        self.assertEqual(result["pass"], 0)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["alternative_recovery"], 1)
        self.assertEqual(result["clarified"], 1)
