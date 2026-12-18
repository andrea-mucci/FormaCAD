"""Public toy graphs. No saved requests, CAD, model calls or training."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_conversation as benchmark
from formacad.fcl import assembly_review, conversation
from formacad.fcl.spec import Design

OUTPUTS = {"27": "[]", "12": "[]", "14": "[]"}
PLATE = dict(
    text="Plate. Length 137 mm. Width 75 mm. Thickness 16 mm. Pocket diameter 25 mm. Depth half the thickness.",
    line="plate length=137 width=75 thickness=16 pocket diameter=25 depth=thickness/2",
    refs=dict(length=2, width=3, thickness=4, diameter=5, depth=6),
)
CONTROL = dict(text="Plate. Thickness unknown.", family="plate", target="thickness")
DUAL = dict(
    text="Transmission. Module 2 mm. Shaft diameter 14 mm. Key width twice the module. Fit gap 0.08 mm. Backlash 0.24 mm. Face width equals shaft diameter. The gears have 28 and 34 teeth.",
    line="transmission module=2 driver=28 driven=34 face=shaft shaft=14 key=module*2 gap=0.08 backlash=0.24",
    refs=dict(module=2, shaft=3, key=4, gap=5, backlash=6, face=7, driver=8, driven=8),
    dual=True,
)
SWAP = dict(
    text=DUAL["text"].replace("Fit gap", "Total clearance"),
    line=DUAL["line"],
    refs=DUAL["refs"],
    swap=True,
)
LINKED = DUAL | dict(
    text=DUAL["text"].replace("Backlash 0.24 mm", "Backlash 0.12 mm more than the total fit gap"),
    line=DUAL["line"].replace("backlash=0.24", "backlash=gap+0.12"),
)


def record(row, **kwargs):
    return json.dumps(dict(row=row, **kwargs))


def view(row, pending=(), **values):
    d = Design.parse(row["line"])
    return dict(
        approved=False,
        family=d.family,
        fields=[
            dict(field=k, suggestion=values.get(k, v), sentence=row["refs"][k])
            for k, v in d.items
            if k not in pending
        ],
        revision="final",
        question=None,
        unresolved_sentences=sorted({row["refs"][k] for k in pending}),
    )


def first():
    before = view(LINKED, {"driver", "driven", "gap", "backlash"})
    before["revision"] = "initial"
    before["question"] = dict(
        kind="ownership",
        field="driver",
        owner="input gear",
        unit="count",
        affected=["driven"],
        sentence=8,
        options=[dict(driver="34", driven="28"), dict(driver="28", driven="34")],
    )
    return before


class ToySession:
    defect = ""
    starts = []

    def start(self, text, outputs=None):
        self.starts.append((text, outputs))
        before = first()
        before["question"]["token"] = "one"
        return before

    def reply(self, answer):
        value = answer["value"]
        if answer == dict(revision="initial", token="one", field="driver", value=value):
            self.roles = dict(driver=value, driven={"28": "34", "34": "28"}[value])
            middle = view(LINKED, {"gap", "backlash"}, **self.roles)
            middle["revision"] = "middle"
            q = middle["question"] = dict(
                kind="convention",
                field="gap",
                unit="mm",
                sentence=5,
                token="two",
                options=[
                    dict(convention="per_side", gap="0.16"),
                    dict(convention="total", gap="0.08"),
                ],
            )
            if value == "34":
                if self.defect == "token":
                    q["token"] = "one"
                elif self.defect == "revision":
                    middle["revision"] = "initial"
                elif self.defect == "options":
                    q["options"][0]["gap"] = "0.08"
                elif self.defect == "citation":
                    q["sentence"] = 6
                elif self.defect == "dependent":
                    middle["fields"].append(
                        dict(field="backlash", suggestion="gap+0.12", sentence=6)
                    )
                elif self.defect == "changed":
                    middle["fields"][0]["sentence"] += 1
            return middle
        if answer != dict(revision="middle", token="two", field="gap", value=value):
            raise ValueError
        gap = {"total": "0.08", "per_side": "0.16"}[value]
        final = view(LINKED, **self.roles, gap=gap)
        if value == "per_side" and self.roles["driver"] == "34":
            if self.defect == "literal":
                final["fields"][-1]["suggestion"] = "0.28"
            elif self.defect == "source":
                final["fields"][-1]["sentence"] = 5
            elif self.defect == "approved":
                final["approved"] = True
            elif self.defect == "pending":
                final["unresolved_sentences"] = [5]
            elif self.defect == "reused":
                final["revision"] = "initial"
            elif self.defect == "failed":
                raise RuntimeError
        return final


class ConversationEvaluationTest(unittest.TestCase):
    def test_public_replay(self):
        for args in ({}, dict(outputs=OUTPUTS)):
            scores = benchmark.score(record(r, **args) for r in (PLATE, CONTROL, SWAP, DUAL))
            self.assertEqual(scores["paired"], {"both": 1})
            for name in benchmark.READERS:
                s = scores[name]
                for k in (
                    "cases",
                    "clear_complete",
                    "link_correct",
                    "controls",
                    "swap_both",
                    "duals",
                ):
                    self.assertEqual(s[k], 1)
                for k in (
                    "target_suggested",
                    "swap_suggested",
                    "dual_suggested",
                    "dual_gap_suggested",
                ):
                    self.assertEqual(s[k], 0)
                self.assertEqual(s["swap_exact_replies"], 2)
                self.assertEqual(s["dual_paths"], 4)
            self.assertEqual(scores["0.29"]["dual_ownership_exact"], 2)
            self.assertEqual(scores["0.29"]["dual_convention_targeted"], 0)
            self.assertEqual(scores["0.29"]["dual_all"], 0)
            for value in ("137", "0.08", "driver", "Transmission", "[]"):
                self.assertNotIn(value, json.dumps(scores))

    def test_clear_graph_pairs_and_exposure(self):
        pending = view(PLATE) | dict(unresolved_sentences=[2])
        wrong = view(PLATE, depth="8")
        with (
            patch.object(
                assembly_review, "review", side_effect=[pending, view(PLATE), view(PLATE)]
            ),
            patch.object(conversation, "review", side_effect=[view(PLATE), wrong, view(PLATE)]),
        ):
            scores = benchmark.score(
                [record(PLATE), record(PLATE | dict(text=PLATE["text"] + " ")), record(CONTROL)]
            )
        self.assertEqual(scores["paired"], dict(gain=1, loss=1))
        self.assertEqual(scores["0.29"]["complete"], 2)
        self.assertEqual(scores["0.29"]["clear_complete"], 1)
        for k in ("target_suggested", "errors", "link_wrong", "full_but_wrong"):
            self.assertEqual(scores["0.30"][k], 1)

    def test_real_sessions_preserve_link_on_all_four_paths(self):
        scores = benchmark.score([record(LINKED)])
        self.assertEqual(scores["0.29"]["dual_exact_paths"], 0)
        current = scores["0.30"]
        self.assertEqual(current["dual_targeted"], 1)
        self.assertEqual(current["dual_ownership_exact"], 2)
        self.assertEqual(current["dual_convention_targeted"], 2)
        self.assertEqual(current["dual_exact_paths"], 4)
        self.assertEqual(current["dual_all"], 1)
        self.assertEqual(current["dual_gap_suggested"], 0)
        self.assertEqual(current["dual_after_gap_suggested"], 0)

    def test_failed_reads_keep_all_denominators(self):
        with (
            patch.object(assembly_review, "review", side_effect=ValueError),
            patch.object(conversation, "review", side_effect=RuntimeError),
        ):
            scores = benchmark.score(map(record, (PLATE, CONTROL, SWAP, DUAL)))
        self.assertEqual(scores["paired"], {"neither": 1})
        for name in benchmark.READERS:
            s = scores[name]
            for k in (
                "failures",
                "control_failures",
                "swap_failures",
                "dual_failures",
                "link_missing",
            ):
                self.assertEqual(s[k], 1)
            self.assertEqual(s["swap_replies"], 2)
            self.assertEqual(s["dual_ownership_replies"], 2)
            self.assertEqual(s["dual_paths"], 4)
            self.assertEqual(s["dual_exact_paths"], 0)

    def test_no_premature_assignment(self):
        for field in ("gap", "backlash", "driver"):
            before = first()
            before["fields"].append(dict(field=field, suggestion="1", sentence=5))
            with patch.object(conversation, "review", return_value=before):
                s = benchmark.score([record(LINKED)])["0.30"]
            self.assertEqual(s["dual_targeted"], 0)
            self.assertEqual(s["dual_suggested" if field == "driver" else "dual_gap_suggested"], 1)
            self.assertEqual(s["dual_exact_paths"], 0)

    def test_every_path_from_fresh_session(self):
        def mutate(text, outputs):
            outputs.clear()
            return first()

        with (
            patch.object(conversation, "review", mutate),
            patch.object(conversation, "Session", ToySession),
        ):
            early = ("options", "citation", "token", "revision", "dependent", "changed")
            late = ("literal", "source", "approved", "pending", "reused", "failed")
            for defect in ("", *early, *late):
                with self.subTest(defect=defect), patch.object(ToySession, "defect", defect):
                    ToySession.starts.clear()
                    s = benchmark.score([record(LINKED, outputs=OUTPUTS)])["0.30"]
                    self.assertEqual(ToySession.starts, [(LINKED["text"], OUTPUTS)] * 4)
                    self.assertEqual(s["dual_targeted"], 1)
                    self.assertEqual(s["dual_after_gap_suggested"], int(defect == "dependent"))
                    self.assertEqual(s["dual_convention_targeted"], 1 if defect in early else 2)
                    self.assertEqual(
                        s["dual_exact_paths"], 2 if defect in early else 3 if defect else 4
                    )
                    self.assertEqual(s["dual_all"], int(not defect))

    def test_invalid_inputs_abort(self):
        for lines in (
            [],
            [record(PLATE)] * 2,
            [record(PLATE), record(DUAL, outputs=OUTPUTS)],
            [record(DUAL, outputs=OUTPUTS | {"27": False})],
            [record(PLATE, outputs={"27": "[]"})],
            [record(CONTROL | dict(target="gap"))],
            [record(DUAL | dict(dual=1))],
            [record(DUAL | dict(swap=True))],
            [record(DUAL | dict(refs=DUAL["refs"] | dict(driver=7)))],
            [record(DUAL | dict(line=DUAL["line"].replace("34", "28")))],
            [record(DUAL | dict(line=DUAL["line"].replace("0.08", "backlash/2")))],
            [record(DUAL | dict(line=DUAL["line"].replace("0.08", "0.11")))],
            [record(LINKED | dict(line=LINKED["line"].replace("gap+0.12", "gap+0.2")))],
            ['{"row": {}, "row": {}}'],
        ):
            with self.assertRaises(ValueError):
                benchmark.score(lines)
