"""Exercise closure of the wording benchmark and whether edits expose source confusion."""

from collections import Counter
import json
from unittest import TestCase

from cadbench import wording9 as w
from cadbench.design import compare_shapes


class Wording9(TestCase):
    def test_frozen_inputs(self):
        rows = list(w.inputs())
        self.assertEqual(len({r["text"] for r in rows}), 240)
        self.assertEqual(rows[:186], list(w.wording8.inputs()))
        self.assertEqual(
            Counter(r["suite"] for r in rows[186:]),
            dict(new_prose=10, new_deferred=10, new_labelled=10, new_swap=4, new_control=20),
        )
        controls = [r for r in rows[186:] if r["request"] is None]
        self.assertEqual(len(controls), 20)
        self.assertEqual(
            {r["reason"] for r in controls},
            {"missing", "conflict", "reference", "negation", "geometry", "unsupported"},
        )

    def test_swaps_preserve_nominal_shape_but_change_edit(self):
        rows = list(w.fresh())
        originals = {r["layout"]: r["request"] for r in rows if r["suite"] == "new_deferred"}
        for row in rows:
            if row["suite"] != "new_swap":
                continue
            with self.subTest(layout=row["layout"]):
                a, b = originals[row["layout"]], row["request"]
                self.assertEqual(a["parameters"], b["parameters"])
                self.assertNotEqual(
                    a["relations"][row["field"]]["source"], b["relations"][row["field"]]["source"]
                )
                edit = w.wording8.edits(a)
                for e, match in [({}, True), (edit, False)]:
                    self.assertEqual(
                        compare_shapes(w.wording8.oracle(a, e), w.wording8.oracle(b, e))["ok"],
                        match,
                    )

    def test_link_precision_and_abstentions(self):
        a = next(r for r in w.fresh() if r["suite"] == "new_deferred")
        b = next(r for r in w.fresh() if r["suite"] == "new_swap")
        rows = [
            a | dict(gen9=dict(outcome="verified", request=a["request"])),
            a | dict(gen9=dict(outcome="wrong_direct", request=b["request"])),
            a | dict(gen9=dict(outcome="asked", request=a["request"])),
            a | dict(gen9=dict(outcome="refused")),
            a | dict(request=None, gen9=dict(outcome="wrong_direct", request=a["request"])),
        ]
        self.assertEqual(w.links(rows, "gen9"), dict(expected=4, predicted=2, correct=1))

    def test_published_comparison(self):
        from cadbench import bench9

        root = w.base.b.ROOT / "results"
        report = json.loads((root / "gen9/wording9.json").read_text())
        rows = report["rows"]
        tasks = list(w.inputs())
        self.assertEqual(report["inputs_sha256"], w.base.b.fingerprint(tasks))
        self.assertEqual(
            report["gen8_comparison_sha256"], w.base.b.digest(root / "gen8/wording8.json")
        )
        self.assertEqual(report["weights"], bench9.weights())
        self.assertEqual(report["wording9_sha256"], w.DIGEST)
        for expected, row in zip(tasks, rows, strict=True):
            self.assertEqual({k: row[k] for k in expected}, expected)
        self.assertEqual(w.summary(rows), report["totals"])
        self.assertEqual(w.pairs(rows, "new_control"), report["paired_controls"])
        self.assertEqual(w.pairs(rows, "new_swap"), report["paired_swaps"])
        for audit in report["fresh_overlap"].values():
            self.assertEqual(audit["shared_prompts"], 0)
            self.assertEqual(audit["shared_graphs"], 0)

    def test_paired_score_needs_both(self):
        for variant in ("new_control", "new_swap"):
            a = dict(layout=1, suite="new_deferred")
            b = dict(layout=1, suite=variant, style="deferred")
            for v in w.VERSIONS:
                a[v] = dict(ok=v != "gen8")
                b[v] = dict(ok=v != "isolated")
            result = w.pairs([a, b], variant)
            self.assertEqual([result[v]["both_passed"] for v in w.VERSIONS], [0, 1, 0])
