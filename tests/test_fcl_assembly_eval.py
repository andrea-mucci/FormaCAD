"""Public toy graphs and simulated reviews. No model or CAD execution."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_assembly as benchmark
from formacad.fcl import assembly_review, cited_review
from formacad.fcl.spec import Design

OUTPUTS = {"27": "[]", "12": "[]", "14": "[]"}
TOY = dict(
    text="Plate. Length 145 mm. Width 70 mm. Thickness 16 mm. Pocket diameter 25 mm. Depth half the thickness.",
    line="plate length=145 width=70 thickness=16 pocket diameter=25 depth=thickness/2",
    refs=dict(length=2, width=3, thickness=4, diameter=5, depth=6),
)
CONTROL = dict(text="Plate. Width pending measurement.", family="plate", target="width")
PAIR = dict(
    text="Gear pair. Module 2 mm. Tooth counts 23 and 31. Face width 11 mm. Bore diameter 12 mm. Shaft diameter 1 mm less than bore diameter. Backlash 0.2 mm.",
    line="gears module=2 driver=23 driven=31 face=11 bore=12 shaft=bore-1 backlash=0.2",
    refs=dict(module=2, driver=3, driven=3, face=4, bore=5, shaft=6, backlash=7),
    swap=True,
)


def record(row, outputs=OUTPUTS):
    return json.dumps(dict(row=row, outputs=outputs))


def exact(row):
    d = Design.parse(row["line"])
    return dict(
        approved=False,
        family=d.family,
        fields=[dict(field=k, suggestion=v, sentence=row["refs"][k]) for k, v in d.items],
        question=None,
        unresolved_sentences=[],
    )


def prompt():
    view = exact(PAIR)
    view["fields"] = [f for f in view["fields"] if f["field"] not in ("driver", "driven")]
    view["question"] = dict(
        kind="ownership",
        field="driver",
        owner="input gear",
        unit="count",
        affected=["driven"],
        sentence=3,
        options=[dict(driver="31", driven="23"), dict(driver="23", driven="31")],
    )
    view["unresolved_sentences"] = [3]
    return view


class AssemblyEvaluationTest(unittest.TestCase):
    def test_public_replay(self):
        observations = benchmark.observe(TOY["text"], OUTPUTS)
        self.assertEqual(set(observations), {"0.28", "rules", "0.29", "staged"})
        result = benchmark.score([record(TOY), record(CONTROL)])
        for name in observations:
            self.assertEqual(result[name]["cases"], 1)
            self.assertEqual(result[name]["controls"], 1)
            self.assertEqual(result[name]["clear_complete"], 1)
            self.assertEqual(result[name]["link_correct"], 1)
            self.assertEqual(result[name]["target_suggested"], 0)
        self.assertEqual(result["paired"]["both"], 1)
        self.assertEqual(result["replay"]["rows"], 2)
        self.assertNotIn("145", json.dumps(result))

    def test_explicit_and_unordered_gears(self):
        explicit = {k: v for k, v in PAIR.items() if k != "swap"}
        explicit["text"] = PAIR["text"].replace(
            "Tooth counts 23 and 31", "Output and input gears have 31 and 23 teeth respectively"
        )
        result = benchmark.score([record(explicit), record(PAIR)])
        self.assertEqual(result["0.28"]["swap_both"], 0)
        for arm in ("rules", "0.29", "staged"):
            self.assertEqual(result[arm]["cases"], 1)
            self.assertEqual(result[arm]["clear_complete"], 1)
            self.assertEqual(result[arm]["swap_suggested"], 0)
            self.assertEqual(result[arm]["swap_targeted"], 1)
            self.assertEqual(result[arm]["swap_exact_replies"], 2)
            self.assertEqual(result[arm]["swap_both"], 1)
        self.assertEqual(result["replay"]["reads_0"], 2)
        self.assertEqual(result["replay"]["different"], 0)

    def test_failed_reads_keep_all_denominators(self):
        def failed(text, read):
            read("27")
            raise ValueError

        with (
            patch.object(assembly_review, "staged", failed),
            patch.object(assembly_review, "review", side_effect=ValueError),
            patch.object(cited_review, "review", side_effect=ValueError),
        ):
            result = benchmark.score([record(TOY), record(CONTROL), record(PAIR)])
        for arm in benchmark.ARMS:
            for k in (
                "cases",
                "controls",
                "swaps",
                "failures",
                "control_failures",
                "swap_failures",
            ):
                self.assertEqual(result[arm][k], 1)
            self.assertEqual(result[arm]["swap_replies"], 2)
            self.assertEqual(result[arm]["literal_missing"], 4)
            self.assertEqual(result[arm]["link_missing"], 1)
        self.assertEqual(result["replay"]["reads"], 3)
        self.assertEqual(result["paired"]["neither"], 1)

    def test_paired_graph_and_open_questions(self):
        wrong = exact(TOY)
        wrong["fields"][-1]["sentence"] -= 1
        pending = exact(TOY) | dict(question=dict(field="depth"), unresolved_sentences=[6])
        with (
            patch.object(cited_review, "review", side_effect=[wrong, exact(TOY)]),
            patch.object(
                assembly_review, "review", side_effect=[wrong, pending, exact(TOY), wrong]
            ),
            patch.object(assembly_review, "staged", return_value=(wrong, ())),
        ):
            result = benchmark.score([record(TOY), record(TOY | dict(text=TOY["text"] + " "))])
        for group in ("paired", "vs_rules"):
            self.assertEqual(result[group], dict(gain=1, loss=1))
        self.assertEqual(result["0.29"]["complete"], 1)
        self.assertEqual(result["0.29"]["clear_complete"], 0)
        self.assertEqual(result["0.29"]["full_but_wrong"], 1)
        self.assertEqual(result["0.29"]["errors"], 1)
        for k in ("fields", "question", "unresolved_sentences"):
            self.assertEqual(result["replay"][k + "_different"], 1)
        self.assertEqual(result["replay"]["reads_0"], 2)

    def test_swap_needs_two_fresh_exact_replies(self):
        outputs = dict.fromkeys(OUTPUTS, "frozen")
        starts = []

        def staged(text, read):
            read("27")
            read("12")
            return prompt(), ("27", "12")

        class Session:
            def start(self, text, evidence=None):
                starts.append(evidence)
                self.token = str(len(starts))
                view = prompt()
                view["question"]["token"] = self.token
                return view | dict(revision="initial")

            def reply(self, answer):
                value = answer["value"]
                if answer != dict(
                    token=self.token, field="driver", value=value, revision="initial"
                ):
                    raise ValueError
                self.token = None
                view = exact(PAIR)
                if value == "31":
                    fields = {f["field"]: f for f in view["fields"]}
                    fields["driver"]["suggestion"] = "31"
                    fields["driven"]["suggestion"] = "23"
                    if defect == "citation":
                        fields["shaft"]["sentence"] = 5
                    elif defect == "formula":
                        fields["shaft"]["suggestion"] = "11"
                    elif defect == "held":
                        raise ValueError
                return view

        with (
            patch.object(assembly_review, "review", return_value=prompt()),
            patch.object(assembly_review, "staged", staged),
            patch.object(assembly_review, "Session", Session),
        ):
            for defect in ("", "citation", "formula", "held"):
                starts.clear()
                result = benchmark.score([record(PAIR, outputs)])
                self.assertEqual(starts, [None] * 2 + [outputs] * 2 + [outputs | {"14": "[]"}] * 2)
                self.assertEqual(result["replay"]["reads_2"], 1)
                self.assertEqual(result["0.28"]["swap_both"], 0)
                for name in ("rules", "0.29", "staged"):
                    self.assertEqual(result[name]["cases"], 0)
                    self.assertEqual(result[name]["swap_targeted"], 1)
                    self.assertEqual(result[name]["swap_exact_replies"], 1 if defect else 2)
                    self.assertEqual(result[name]["swap_both"], int(not defect))

    def test_incomplete_or_leading_questions(self):
        wrong = prompt()
        wrong["question"]["options"][1] = wrong["question"]["options"][0]
        leading = prompt()
        leading["fields"].append(dict(field="driven", suggestion="31", sentence=3))
        with (
            patch.object(assembly_review, "review", side_effect=[wrong, leading]),
            patch.object(assembly_review, "staged", return_value=(wrong, ())),
        ):
            result = benchmark.score([record(PAIR)])
        self.assertEqual(result["0.29"]["swap_suggested"], 1)
        for name in ("rules", "0.29", "staged"):
            self.assertEqual(result[name]["swap_targeted"], 0)
            self.assertEqual(result[name]["swap_wrong_question"], 1)

    def test_invalid_inputs_abort(self):
        for lines in (
            [],
            [record(TOY)] * 2,
            [record(TOY, {"27": "[]"})],
            [record(TOY, OUTPUTS | {"27": []})],
            [record(TOY, OUTPUTS | {"13": "[]"})],
            [record(TOY | dict(unknown=0))],
            [record(CONTROL | dict(target="shaft"))],
            [record(PAIR | dict(swap=1))],
            [record(PAIR | dict(refs={"driver": 2}))],
            [record(PAIR | dict(refs=PAIR["refs"] | dict(driven=2)))],
            [record(PAIR | dict(line=PAIR["line"].replace("31", "23")))],
            [record(TOY | dict(swap=True))],
            ['{"row": {}, "row": {}, "outputs": {}}'],
        ):
            with self.assertRaises(ValueError):
                benchmark.score(lines)
