"""Public toy transmissions. No saved requests, model calls, CAD or training."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_partial as benchmark
from formacad.fcl import conversation, partial
from formacad.fcl.spec import Design
from tests.test_fcl_conversation_eval import CONTROL, DUAL, OUTPUTS, PLATE, SWAP, record

BASE = dict(
    text="Transmission. Shaft diameter 14 mm. Key width twice the module. Fit gap 0.08 mm. The gears have 28 and 34 teeth.",
    line="transmission module=2 driver=28 driven=34 face=12 shaft=14 key=module*2 gap=0.08 backlash=0.24",
    refs=dict(module=0, driver=5, driven=5, face=0, shaft=2, key=3, gap=4, backlash=0),
    missing=["module", "backlash", "face"],
    unordered=True,
    unqualified=True,
)
SINGLE = dict(
    text="Transmission. Module 2 mm. Shaft diameter 14 mm. Key width twice the module. Total clearance 0.08 mm. Face width equals shaft diameter. The driver has 28 teeth and the driven gear has 34 teeth.",
    line=DUAL["line"],
    refs=dict(module=2, driver=7, driven=7, face=6, shaft=3, key=4, gap=5, backlash=0),
    missing=["backlash"],
    unordered=False,
    unqualified=False,
)


class ToySession:
    """Five turns. A known field is independently recovered on turn two."""

    starts = []
    defect = ""
    order = ("face", "gap", "driver", "module", "backlash")

    def __init__(self):
        self.values = dict(Design.parse(BASE["line"]).items)
        self.step = 0

    def start(self, text, outputs=None):
        self.starts.append((text, outputs and outputs.copy()))
        if outputs:
            outputs.clear()
        return self.view()

    def reply(self, answer):
        i = self.step
        key = self.order[i]
        value = answer["value"]
        expected = dict(token=f"t{i}", revision=f"r{i}", field=key, value=value)
        if answer != expected:
            raise ValueError
        if key == "gap":
            self.values[key] = {"total": "0.08", "per_side": "0.16"}[value]
        elif key == "driver":
            self.values[key] = value
            self.values["driven"] = {"34": "28", "28": "34"}[value]
        elif value != self.values[key]:
            raise ValueError
        self.step += 1
        return self.view()

    def view(self):
        i = self.step
        visible = set(self.order[:i])
        if i:
            visible.add("shaft")
        if "module" in visible:
            visible.add("key")
        if "driver" in visible:
            visible.add("driven")
        rows = {
            k: dict(field=k, sentence=BASE["refs"][k], suggestion=self.values[k]) for k in visible
        }
        if "key" in rows:
            rows["key"]["resolved_mm"] = "4"
        view = dict(
            family="transmission",
            approved=False,
            fields=list(rows.values()),
            question=None,
            revision=f"r{i}",
            unresolved_sentences=[],
        )
        if i < len(self.order):
            key = self.order[i]
            q = view["question"] = dict(
                field=key, token=f"t{i}", kind="measurement", sentence=0, unit="mm"
            )
            if key == "driver":
                q.update(
                    kind="ownership",
                    sentence=5,
                    unit="count",
                    owner="input gear",
                    affected=["driven"],
                    options=[dict(driver="34", driven="28"), dict(driver="28", driven="34")],
                )
            if key == "gap":
                q.update(
                    kind="convention",
                    sentence=4,
                    options=[
                        dict(convention="per_side", gap="0.16"),
                        dict(convention="total", gap="0.08"),
                    ],
                )
        # Corrupt only the fourth possible interpretation.
        if self.values["driver"] == "34" and self.values["gap"] == "0.16":
            self.break_view(i, view, rows)
        return view

    def break_view(self, i, view, rows):
        q = view["question"]
        if i == 3:
            if self.defect == "token":
                q["token"] = "t0"
            if self.defect == "revision":
                view["revision"] = "r0"
            if self.defect == "repeat":
                q["field"] = "face"
            if self.defect == "citation":
                q["sentence"] = False
            if self.defect == "premature":
                view["fields"].append(dict(field="key", sentence=3, suggestion="module*2"))
            if self.defect == "changed":
                rows["shaft"]["owner"] = "other"
            if self.defect == "stalled":
                view["question"] = None
        if i == 5:
            if self.defect == "source":
                rows["backlash"]["sentence"] = 1
            if self.defect == "resolved":
                rows["key"]["resolved_mm"] = "3"
            if self.defect == "pending":
                view["unresolved_sentences"] = [5]
            if self.defect == "approved":
                view["approved"] = True
            if self.defect == "failed":
                raise RuntimeError


class PartialEvaluationTest(unittest.TestCase):
    def test_existing_protocol(self):
        for args in ({}, dict(outputs=OUTPUTS)):
            scores = benchmark.score(record(r, **args) for r in (PLATE, CONTROL, SWAP, DUAL))
            self.assertEqual(scores["paired"], {"both": 1})
            self.assertFalse(scores["partial_paired"])
            for name in benchmark.READERS:
                s = scores[name]
                self.assertEqual(s["controls"], 1)
                self.assertEqual(s["swap_both"], 1)
                self.assertEqual(s["dual_all"], 1)
                self.assertEqual(s["dual_exact_paths"], 4)

    def test_real_missing_literal(self):
        scores = benchmark.score([record(SINGLE)])
        old = scores["0.30"]
        self.assertEqual(old["partial_first_targeted"], 1)
        self.assertEqual(old["partial_targeted"], 1)
        self.assertEqual(old["partial_wrong_question"], 0)
        self.assertEqual(old["partial_answerable"], 0)
        self.assertEqual(old["partial_progress"], 0)
        self.assertEqual(old["partial_exact_paths"], 0)
        self.assertEqual(scores["0.31"]["partial_answerable"], 1)
        self.assertEqual(scores["0.31"]["partial_exact_paths"], 1)
        self.assertEqual(scores["partial_paired"], {"gain": 1})
        for word in ("shaft", "0.08", "Transmission", "backlash"):
            self.assertNotIn(word, json.dumps(scores))

    def test_only_legacy_unanswerable_missing_is_targeted(self):
        view = conversation.review(SINGLE["text"])
        pending = {"backlash"}
        orders, sides = benchmark._variants(SINGLE)

        def target(reader, **changes):
            proposal = view | dict(question=view["question"] | changes)
            return benchmark._question(reader, proposal, SINGLE, pending, orders, sides)

        self.assertEqual(target(conversation, sentence=0), "backlash")
        for changes in (
            dict(sentence=1),
            dict(sentence=False),
            dict(field="key"),
            dict(unit="cm"),
            dict(token="one"),
        ):
            with self.assertRaises(ValueError):
                target(conversation, **changes)
        with self.assertRaises(ValueError):
            target(partial, sentence=0)

    def test_real_five_turns_all_interpretations(self):
        scores = benchmark.score([record(BASE)])
        self.assertEqual(scores["0.30"]["partial_exact_paths"], 0)
        s = scores["0.31"]
        self.assertEqual(s["partial_known_correct"], 1)
        self.assertEqual(s["partial_premature"], 0)
        self.assertEqual(s["partial_progress"], 20)
        self.assertEqual(s["partial_exact_paths"], 4)
        self.assertEqual(s["partial_all"], 1)

    def test_all_paths_fresh_sessions_and_any_order(self):
        for order in (ToySession.order, ToySession.order[::-1]):
            with (
                patch.object(ToySession, "order", order),
                patch.object(partial, "Session", ToySession),
                patch.object(partial, "review", return_value=ToySession().view()),
            ):
                ToySession.starts.clear()
                s = benchmark.score([record(BASE, outputs=OUTPUTS)])["0.31"]
                self.assertEqual(ToySession.starts, [(BASE["text"], OUTPUTS)] * 4)
                self.assertEqual(s["partial_known_fields"], 1)
                self.assertEqual(s["partial_known_correct"], 0)
                self.assertEqual(s["partial_withheld_fields"], 7)
                for k in ("turns", "questions", "targeted", "answerable", "progress"):
                    self.assertEqual(s["partial_" + k], 20)
                self.assertEqual(s["partial_exact_paths"], 4)
                self.assertEqual(s["partial_all"], 1)

    def test_no_credit_for_defective_path_but_retain_progress(self):
        early = ("token", "revision", "repeat", "citation", "premature", "changed", "stalled")
        late = ("source", "resolved", "pending", "approved", "failed")
        for defect in early + late:
            with (
                self.subTest(defect=defect),
                patch.object(ToySession, "defect", defect),
                patch.object(partial, "Session", ToySession),
                patch.object(partial, "review", return_value=ToySession().view()),
                patch.object(conversation, "Session", side_effect=ValueError),
                patch.object(conversation, "review", side_effect=ValueError),
            ):
                s = benchmark.score([record(BASE)])["0.31"]
                self.assertEqual(s["partial_all"], 0)
                self.assertEqual(s["partial_exact_paths"], 3)
                self.assertEqual(s["partial_turns"], 20)
                self.assertGreaterEqual(s["partial_progress"], 17)
                self.assertEqual(s["partial_path_premature"], int(defect == "premature"))
                self.assertEqual(s["partial_path_wrong"], int(defect == "source"))
                self.assertEqual(s["partial_wrong_question"], int(defect in ("repeat", "citation")))

    def test_preview_counts_transitive_dependencies_and_questions_independently(self):
        chain = SINGLE | dict(
            line=SINGLE["line"].replace("shaft=14", "shaft=key+10"),
            refs=SINGLE["refs"] | dict(module=0),
            missing=["backlash", "module"],
        )
        view = ToySession().view()
        view["question"]["field"] = "module"
        view["fields"] = [
            dict(field="face", sentence=6, suggestion="shaft"),
            dict(field="driver", sentence=7, suggestion="28"),
            dict(field="driven", sentence=1, suggestion="34"),
        ]
        with patch.object(partial, "review", return_value=view):
            s = benchmark.score([record(chain)])["0.31"]
        self.assertEqual(s["partial_first_targeted"], 1)
        self.assertEqual(s["partial_known_correct"], 1)
        self.assertEqual(s["partial_known_wrong"], 1)
        self.assertEqual(s["partial_suggested"], 1)
        self.assertEqual(s["partial_premature"], 1)
        self.assertEqual(s["partial_withheld_fields"], 5)

    def test_failures_preserve_denominators(self):
        with (
            patch.object(conversation, "review", side_effect=ValueError),
            patch.object(partial, "review", side_effect=RuntimeError),
            patch.object(conversation, "Session", side_effect=ValueError),
            patch.object(partial, "Session", side_effect=RuntimeError),
        ):
            scores = benchmark.score(map(record, (SINGLE, BASE)))
        self.assertEqual(scores["partial_paired"], {"neither": 2})
        for name in benchmark.READERS:
            s = scores[name]
            self.assertEqual(s["partial_failures"], 2)
            self.assertEqual(s["partial_paths"], 5)
            self.assertEqual(s["partial_path_failures"], 5)
            self.assertEqual(s["partial_turns"], 21)
            self.assertEqual(s["partial_known_fields"], 8)
            self.assertEqual(s["partial_withheld_fields"], 8)
            self.assertEqual(s["partial_exact_paths"], 0)

    def test_bad_rows_abort_before_replay(self):
        for changes in (
            dict(missing=[]),
            dict(missing="face"),
            dict(missing=[{}]),
            dict(missing=["face"] * 2),
            dict(missing=[*BASE["missing"], "shaft"]),
            dict(missing=["driver"]),
            dict(missing=["gap"]),
            dict(missing=["key"], refs=dict.fromkeys(BASE["refs"], 2) | {"key": 0}),
            dict(unordered=1),
            dict(unqualified=None),
            dict(dual=True),
            dict(refs=BASE["refs"] | {"driver": 2}),
            dict(refs=BASE["refs"] | {"module": False}),
            dict(refs=BASE["refs"] | {"key": 6}),
            dict(refs=BASE["refs"] | {"face": 1}),
            dict(refs={}),
            dict(refs=[]),
            dict(line=False),
            dict(line=BASE["line"].replace("gap=0.08", "gap=0.080")),
            dict(line=BASE["line"].replace("gap=0.08", "gap=0.11")),
            dict(line=BASE["line"].replace("gap=0.08", "gap=backlash/2")),
            dict(line=BASE["line"].replace("34", "28")),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                benchmark.score([record(BASE | changes)])
        for lines in (
            [],
            [record(None)],
            [record(["text"])],
            [record(BASE | dict(text=[]))],
            [record(BASE)] * 2,
            [record(BASE, outputs=None)],
            [record(BASE, outputs=OUTPUTS), record(SINGLE)],
            [record(BASE, outputs=OUTPUTS | {"27": False})],
            ['{"row": {}, "row": {}}'],
        ):
            with self.assertRaises(ValueError):
                benchmark.score(lines)
