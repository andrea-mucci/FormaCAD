"""Isolated gate tests. Deliberately vary evidence without changing CAD proposals."""

from copy import deepcopy
import json
import unittest

from cadbench.policy5 import apply


def proposal():
    bindings = [dict(source="16 mm", parameter="u"), dict(source="23 mm", parameter="v")]
    f = dict(kind="hole", x="u", y="v", mirror="y")

    def item(i, **changes):
        return dict(id=i, request=dict(features=[f | changes]), bindings=bindings)

    return item(1) | dict(
        clarification=dict(question="Reflect?", required=True),
        selection=dict(selected=1),
        candidates=[item(1), item(2, mirror="none")],
        questions=["Reflect?", "Confirm the reflection direction for feature 1.", "Check size."],
    )


TEXT = "Mirror the hole across the X axis at X 16 mm, Y 23 mm."


class Policy(unittest.TestCase):
    def test_axis_and_trace(self):
        a = proposal()
        old = deepcopy(a)
        b = apply(TEXT, a)
        self.assertIsNone(b["clarification"])
        self.assertEqual(b["questions"], ["Check size."])
        self.assertEqual(b["policy"]["conflicts"], {"2": "feature 1 mirror"})
        self.assertEqual(b["candidates"], a["candidates"])
        self.assertEqual(a, old)
        self.assertEqual(json.loads(json.dumps(b)), b)

    def test_ask_when_unsupported(self):
        for prompt in (
            TEXT.replace("X axis", "Y axis"),
            TEXT.replace("X axis", "X axis and the Y axis"),
            TEXT + " Or use the opposite side.",
            "Maybe " + TEXT,
            TEXT.replace("Mirror", "Do not mirror"),
            TEXT.replace("16 mm", "116 mm"),
            TEXT.replace(", Y", ". Y"),
            TEXT.replace("Mirror the hole across the X axis", "Place one hole"),
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(apply(prompt, proposal())["clarification"])

    def test_expanded_reading_is_preserved(self):
        a = proposal()
        a["candidates"][0]["reading"] = "first boss"
        self.assertTrue(apply(TEXT, a)["clarification"])

    def test_every_alternative_needs_a_conflict(self):
        a = proposal()
        other = deepcopy(a["candidates"][0])
        other["id"] = 3
        other["request"]["features"][0]["x_from"] = "left"
        a["candidates"].append(other)
        self.assertTrue(apply(TEXT, a)["clarification"])

    def test_distinct_slot_sentences(self):
        a = proposal()
        a["bindings"].extend(
            [dict(source="2 cm", parameter="x2"), dict(source="4 cm", parameter="y2")]
        )
        for c in a["candidates"]:
            c["request"]["features"][0].update(kind="slot_x", mirror="none")
            c["request"]["features"].append(
                dict(kind="slot_y" if c["id"] == 1 else "slot_x", x="x2", y="y2")
            )
        a["request"] = a["candidates"][0]["request"]
        text = "Horizontal slot, X 16 mm Y 23 mm. Vertical slot, X 2 cm Y 4 cm."
        self.assertIsNone(apply(text, a)["clarification"])
        self.assertTrue(apply(text.replace("Vertical ", ""), a)["clarification"])

    def test_singleton_reminder(self):
        a = proposal()
        a.update(clarification=None, candidates=a["candidates"][:1], questions=a["questions"][1:])
        self.assertEqual(apply(TEXT, a)["questions"], ["Check size."])
