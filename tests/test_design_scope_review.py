"""Forward-only safety checks. Even unanimous proposals need independent evidence."""

from dataclasses import replace
import unittest

from formacad.data.design_schema import Program
from formacad.inspect import design_scope
from formacad.models import design_text
from tests.test_assembly_language import SHAFT, WORDS
from tests.test_design_binding_review import POT, PROMPT, swap


def reviewed(sentence, graph, *, unknown=()):
    request = design_text.parse(sentence, bindings=True)
    vocab = set(design_text.vocabulary([request])).difference(unknown)
    raw = design_text.Proposal(graph, "draft", 1.0)
    return design_scope.decide(request, [raw] * 3, vocab, votes=3, threshold=0.8)


class ScopeReviewTest(unittest.TestCase):
    def test_explicit_insertion_does_not_change_quantities_or_proposal(self):
        for clause in (
            "length of each bush inside the housing = 15mm",
            "1.5 cm for the length of the bushing within the casing",
            "each bushing extends 15 mm into the housing",
            "bush penetration depth 1.5 cm",
            "barrel length without the flange 15 mm",
        ):
            with self.subTest(clause=clause):
                prompt = WORDS.replace("barrel length 15 mm", clause)
                req = design_text.parse(prompt, bindings=True)
                vocab = design_text.vocabulary([req])
                raw = design_text.Proposal(SHAFT, "draft", 1.0)
                self.assertIs(design_scope.guard(req, raw, vocab), raw)
                self.assertEqual(req, design_text.parse(prompt, bindings=True))
                for other in ("span", "length", "flange", "wall", "shell"):
                    self.assertIsNone(reviewed(prompt, swap(SHAFT, "height", other)).program)

    def test_ambiguous_length_or_missing_housing_evidence_is_withheld(self):
        for label in (
            "bushing length",
            "length of each bushing",
            "length of the bush including the flange",
            "shaft insertion inside the housing",
            "length of each bushing and the housing",
            "housing insertion",
        ):
            self.assertIsNone(reviewed(WORDS.replace("barrel length", label), SHAFT).program)
        prompt = WORDS.replace("barrel length", "length of each bush inside the housing")
        for bad in (
            prompt.replace("housing length", "length"),
            prompt.replace("housing length", "barrel length"),
            prompt + " Housing span 63 mm.",
            prompt + " Bushing insertion 16 mm.",
            prompt.replace("15 mm", "15"),
        ):
            self.assertIsNone(reviewed(bad, SHAFT).program)

    def test_casing_labels_must_match_housing_and_bush_walls_remain_independent(self):
        prompt = WORDS.replace("housing", "casing").replace("bushing wall", "barrel wall")
        self.assertEqual(reviewed(prompt, SHAFT).program, SHAFT)
        self.assertIsNone(reviewed(prompt, swap(SHAFT, "shell", "wall")).program)
        self.assertIsNone(reviewed(prompt.replace("casing wall", "barrel wall"), SHAFT).program)
        self.assertIsNone(reviewed(prompt.replace("diametral", "radial"), SHAFT).program)
        self.assertIsNone(reviewed(prompt + " Add a spacer.", SHAFT).program)

    def test_planter_context_does_not_whitelist_arbitrary_ornament_instructions(self):
        prompt = PROMPT.replace("Planter OD", "Windowsill planter body OD before decoration")
        unknown = {"windowsill", "decoration", "before"}
        self.assertEqual(reviewed(prompt, POT, unknown=unknown).program, POT)
        self.assertIsNone(reviewed(prompt, swap(POT, "wall", "floor"), unknown=unknown).program)
        for sentence in (
            prompt + " Add decoration.",
            PROMPT + " Add decoration.",
            PROMPT.replace("clockwise", "counterclockwise"),
            PROMPT.replace("saucer", "support"),
            PROMPT.replace("0.4 cm", "0.4 mm"),
        ):
            self.assertIsNone(reviewed(sentence, POT).program)
        other = PROMPT + " Add a torus."
        self.assertEqual(reviewed(other, POT, unknown={"torus"}).reason, "unfamiliar-language")

    def test_familiar_words_can_describe_unsupported_shapes_and_locations(self):
        for extra in (
            "Add a bushing.",
            "Add another bushing.",
            "Make a hollow shaft.",
            "Flanges facing each other.",
            "Put a flange on the shaft.",
            "Include a second spacer.",
            "Fill the housing.",
            "Add a ring.",
        ):
            self.assertEqual(reviewed(WORDS + " " + extra, SHAFT).reason, "unsupported-feature")
        for extra in (
            "Make a rolled rim.",
            "Include internal spiral ribs.",
            "Add a ring at the bottom.",
            "Add a second tray.",
            "Put holes in the saucer.",
        ):
            self.assertEqual(reviewed(PROMPT + " " + extra, POT).reason, "unsupported-feature")

    def test_ring_of_drains_means_a_pattern_and_not_a_new_part(self):
        pot = Program(
            ("planter", "drain"), dict(diameter=100, height=140, wall=3, floor=5, drains=5, bore=4)
        )
        prompt = "Planter OD 100mm, height 140mm, 3mm walls, floor 0.5cm."
        prompt += " Add a ring of drains, 5 holes, drain diameter 4mm."
        self.assertEqual(reviewed(prompt, pot).program, pot)
        self.assertIsNone(reviewed(prompt + " Attach a ring.", pot).program)
        self.assertIsNone(reviewed(prompt.replace("5 holes", "5 side holes"), pot).program)

    def test_corner_holes_and_top_pocket_cannot_move_or_repeat(self):
        plate = Program(
            ("plate", "drill", "pocket"),
            dict(length=118, width=78, thickness=12, diameter=30, depth=4, bore=6, inset=10),
        )
        prompt = (
            "Plate length 118mm, width 78mm, thickness 12mm. Four corner holes, "
            "hole diameter 6mm, inset 10mm. Central pocket, diameter 30mm, depth 4mm."
        )
        self.assertEqual(reviewed(prompt, plate).program, plate)
        for bad in (
            prompt.replace("corner holes", "central holes"),
            prompt.replace("Central pocket", "Bottom pocket"),
            prompt + " Add a second pocket.",
        ):
            self.assertEqual(reviewed(bad, plate).reason, "unsupported-feature")

    def test_reject_incompatible_ring_placement_or_extra_parts(self):
        ring = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=20, wall=4, height=10, tolerance=0.05, clearance=0.4),
        )
        prompt = (
            "Ring in a flush seat. OD 44mm, ID 20mm, height 10mm, radial wall 4mm, "
            "diametral clearance .4 mm, tolerance +/-.05 mm."
        )
        self.assertEqual(reviewed(prompt, ring).program, ring)
        for extra in ("Put it above the seat.", "Add another ring.", "Make a housing."):
            self.assertEqual(reviewed(prompt + " " + extra, ring).reason, "unsupported-feature")

    def test_original_refusal_confidence_and_consensus_still_apply(self):
        request = design_text.parse(WORDS, bindings=True)
        vocab = design_text.vocabulary([request])
        ask = design_text.Proposal(None, "missing-height")
        self.assertIs(design_scope.guard(request, ask, vocab), ask)
        raw = design_text.Proposal(SHAFT, "draft", 1.0)
        for last in (ask, replace(raw, confidence=0.79), replace(raw, confidence=float("nan"))):
            result = design_scope.decide(request, [raw, raw, last], vocab, votes=3, threshold=0.8)
            self.assertIsNone(result.program)
