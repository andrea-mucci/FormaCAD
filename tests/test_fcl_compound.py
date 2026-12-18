"""Public examples for the opt-in two-stage worksheet."""

import unittest
from fractions import Fraction
from itertools import product

from formacad.fcl import compound


def stages(first=None, second=None):
    return [
        dict(
            gears={"Blue": 20, "Coral": 30},
            intermediate=first,
            dimensions=dict(
                module="2.00",
                face="shaft",
                shaft="14",
                key="module*2",
                gap="0.08",
                backlash="gap+0.14",
            ),
        ),
        dict(
            gears={"Dune": 24, "Flint": 33},
            intermediate=second,
            dimensions=dict(
                module="2.25",
                face="15",
                shaft="face-1",
                key="shaft-10",
                gap="0.125",
                backlash="gap*2",
            ),
        ),
    ]


def answer(view, value):
    q = view["question"]
    return dict(token=q["token"], field=q["field"], revision=view["revision"], value=value)


class CompoundTests(unittest.TestCase):
    def test_exact_linked_quantities_and_separate_fits(self):
        request = stages("Coral", "Dune")
        result = compound.review(request, closed=True)
        a, b = result["stages"]
        self.assertEqual((a["driver"], a["driven"]), ("Blue", "Coral"))
        self.assertEqual((b["driver"], b["driven"]), ("Dune", "Flint"))
        self.assertEqual(a["resolved_mm"]["backlash"], "0.22")
        self.assertEqual(b["resolved_mm"]["backlash"], "0.25")
        self.assertEqual(a["fit_mm"]["bore"], "14.08")
        self.assertEqual(b["fit_mm"]["keyway_width"], "4.125")
        self.assertEqual(a["centre_distance_mm"], "50")
        self.assertEqual(b["centre_distance_mm"], "64.125")
        self.assertEqual(
            result["common_shaft"],
            dict(gears=["Coral", "Dune"], diameter_mm="14", key_width_mm="4"),
        )
        self.assertEqual(a["output_per_input_turn"], "-2/3")
        self.assertEqual(b["output_per_input_turn"], "-8/11")
        self.assertEqual(result["output_per_input_turn"], "16/33")
        self.assertIsNone(result["question"])
        self.assertFalse(result["approved"])
        self.assertNotIn("line", result)
        self.assertIn("No combined solid", result["limits"])
        reverse = compound.review(request[::-1], closed=True)
        self.assertEqual(
            Fraction(reverse["output_per_input_turn"]) * Fraction(result["output_per_input_turn"]),
            1,
        )

    def test_all_four_paths_ask_only_for_the_member_of_one_stage(self):
        for first, second in product(("Blue", "Coral"), ("Dune", "Flint")):
            with self.subTest(first=first, second=second):
                session = compound.Session()
                start = session.start(stages(), closed=True)
                self.assertEqual(start["question"]["field"], "stage1.intermediate")
                self.assertEqual(start["question"]["options"], ["Blue", "Coral"])
                self.assertIsNone(start["stages"][0]["driver"])
                middle = session.reply(answer(start, first))
                self.assertEqual(middle["question"]["field"], "stage2.intermediate")
                self.assertEqual(middle["question"]["options"], ["Dune", "Flint"])
                self.assertEqual(middle["stages"][0]["driven"], first)
                self.assertNotEqual(start["question"]["token"], middle["question"]["token"])
                for view in (start, middle):
                    self.assertIsNone(view["output_per_input_turn"])
                    self.assertIsNone(view["stages"][1]["driver"])
                    self.assertIsNone(view["stages"][1]["output_per_input_turn"])
                done = session.reply(answer(middle, second))
                self.assertEqual(done["stages"][0], middle["stages"][0])
                self.assertEqual(done["stages"][1]["driver"], second)
                self.assertEqual(done["common_shaft"]["gears"], [first, second])
                self.assertEqual(done, compound.review(stages(first, second), closed=True))
                r1 = Fraction(20, 30) if first == "Coral" else Fraction(30, 20)
                r2 = Fraction(24, 33) if second == "Dune" else Fraction(33, 24)
                self.assertEqual(Fraction(done["output_per_input_turn"]), r1 * r2)
                self.assertEqual(len({v["revision"] for v in (start, middle, done)}), 3)
                for view in (start, middle, done):
                    self.assertFalse(view["approved"])
                    for i, stage in enumerate(view["stages"]):
                        self.assertEqual(stage["dimensions"], stages()[i]["dimensions"])
                        self.assertEqual(stage["resolved_mm"], done["stages"][i]["resolved_mm"])
                        self.assertEqual(
                            stage["centre_distance_mm"], done["stages"][i]["centre_distance_mm"]
                        )

    def test_only_the_unknown_stage_is_asked_even_for_equal_counts(self):
        request = stages("Blue", None)
        request[1]["gears"]["Flint"] = 24
        preview = compound.review(request, closed=True)
        self.assertNotIn("token", preview["question"])
        self.assertEqual(preview["question"]["stage"], 2)
        self.assertIsNone(preview["output_per_input_turn"])
        session = compound.Session()
        view = session.start(request, closed=True)
        done = session.reply(answer(view, "Flint"))
        self.assertEqual(done["stages"][0], preview["stages"][0])
        self.assertEqual(done["stages"][1]["driver"], "Flint")
        self.assertEqual(done["output_per_input_turn"], "1.5")

    def test_closed_ordered_pairs_only(self):
        for closed in (False, None, 1, "true"):
            with self.subTest(closed=closed), self.assertRaises(ValueError):
                compound.review(stages(), closed=closed)
        with self.assertRaises(ValueError):
            compound.Session().start(stages())
        a, b = stages()
        for request in (
            [a],
            [a, b, b],
            [a, b | dict(idler="Extra")],
            [a, b | dict(driver="Flint")],
            [a, dict(gears=b["gears"], dimensions=b["dimensions"])],
            [a, b | dict(intermediate="Blue")],
            [a, b | dict(intermediate="flint")],
            [a, b | dict(intermediate=["Dune", "Flint"])],
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                compound.review(request, closed=True)

    def test_names_and_counts_must_be_unambiguous(self):
        for gears in (
            {"Blue": 24, "Flint": 33},
            {"blue": 24, "Flint": 33},
            {"A": 18, "a": 19},
            {"X": 22},
            {"X": 22, "Y": 33, "Z": 28},
            {"": 18, "Y": 28},
            {"X\n": 20, "Y": 28},
            {1: 20, "Y": 28},
            *({"X": value, "Y": 28} for value in (True, "20", 20.0, 17, 37, 10**5000)),
        ):
            with self.assertRaises(ValueError):
                request = stages()
                request[1]["gears"] = gears
                compound.review(request, closed=True)

    def test_validate_both_stages_before_any_question(self):
        for index, change in product(
            (0, 1),
            (
                dict(gap="0.05"),
                dict(module="2.51"),
                dict(face="shaft", shaft="face"),
                dict(key="stage1.key"),
                dict(key="driver"),
                dict(key="bore"),
                dict(backlash="gap+0.27"),
                dict(face="shaft+6"),
                dict(shaft=14),
                dict(key="3.99"),
                dict(shaft="14.000001", key="4"),
                dict(key="4.000001"),
                dict(gap="0.08", gap_basis="per_side"),
            ),
        ):
            with self.subTest(index=index, change=change), self.assertRaises(ValueError):
                request = stages()
                request[index]["dimensions"].update(change)
                compound.Session().start(request, closed=True)
        request = stages()
        del request[1]["dimensions"]["module"]
        with self.assertRaises(ValueError):
            compound.review(request, closed=True)

    def test_revision_tracks_expression_even_when_value_stays_equal(self):
        request = stages(None, "Dune")
        before = compound.review(request, closed=True)
        request[0]["dimensions"]["key"] = "4"
        after = compound.review(request, closed=True)
        self.assertEqual(before["common_shaft"], after["common_shaft"])
        self.assertNotEqual(before["revision"], after["revision"])


class GuardTests(unittest.TestCase):
    def test_mutable_inputs_and_views_cannot_change_private_bindings(self):
        request = stages(None, "Dune")
        session = compound.Session()
        view = session.start(request, closed=True)
        request[0]["dimensions"]["face"] = "15"
        request[1]["intermediate"] = "Flint"
        view["stages"][1]["gears"]["Dune"] = 34
        view["stages"][0]["dimensions"].clear()
        view["question"]["options"].clear()
        view["common_shaft"]["gears"][1] = "Flint"
        done = session.reply(answer(view, "Coral"))
        self.assertEqual(done, compound.review(stages("Coral", "Dune"), closed=True))

    def test_one_attempt_even_on_forged_answers(self):
        for patch in (
            dict(value="Dune"),
            dict(value="blue"),
            dict(value=20),
            dict(value=["Blue"]),
            dict(revision="wrong"),
            dict(token="wrong"),
            dict(field="stage2.intermediate"),
            dict(dimensions={"face": "16"}),
        ):
            with self.subTest(patch=patch):
                session = compound.Session()
                view = session.start(stages(), closed=True)
                view["question"]["options"].append("Dune")
                original = answer(view, "Blue")
                for attempt in (original | patch, original):
                    with self.assertRaises(ValueError):
                        session.reply(attempt)

    def test_no_replay_after_a_valid_reply_or_an_invalid_restart(self):
        session = compound.Session()
        start = session.start(stages(), closed=True)
        first = answer(start, "Coral")
        middle = session.reply(first)
        for attempt in (first, answer(middle, "Dune")):
            with self.assertRaises(ValueError):
                session.reply(attempt)
        view = session.start(stages(), closed=True)
        with self.assertRaises(ValueError):
            session.start(stages(), closed=False)
        with self.assertRaises(ValueError):
            session.reply(answer(view, "Coral"))

    def test_identical_revisions_cannot_share_tokens(self):
        a, b = compound.Session(), compound.Session()
        one, two = (s.start(stages("Coral"), closed=True) for s in (a, b))
        self.assertEqual(one["revision"], two["revision"])
        with self.assertRaises(ValueError):
            b.reply(answer(one, "Dune"))
        a.reply(answer(one, "Dune"))
        with self.assertRaises(ValueError):
            a.reply(answer(one, "Dune"))
