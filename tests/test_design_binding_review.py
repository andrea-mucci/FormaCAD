"""Forward-only checks. Give even adversarial proposals unanimous confidence."""

from dataclasses import replace
import unittest

from formacad.data.design_schema import Program
from formacad.inspect import design_binding_review as review
from formacad.models import design_text as text
from tests.test_assembly_language import SHAFT, WORDS

POT = Program(
    ("planter", "spiral", "saucer"),
    dict(diameter=100, height=140, wall=3, floor=5, ribs=7, twist=-65, clearance=2),
)
PROMPT = (
    "Planter OD 100mm, height 140mm, 3mm walls, floor 0.5cm. "
    "7 spiral ribs, twist 65 deg clockwise viewed from above. "
    "Include a saucer, diametral gap 0.4 cm."
)


def check(sentence, program, unknown=()):
    request = text.parse(sentence, bindings=True)
    vocab = set(text.vocabulary([request])).difference(unknown)
    raw = text.Proposal(program, "draft", 0.99)
    return review.decide(request, [raw] * 3, vocab, votes=3, threshold=0.8)


def swap(program, a, b):
    v = program.values
    return Program(program.ops, {**v, a: v[b], b: v[a]})


class BindingReview(unittest.TestCase):
    def test_explicit_magnitude_direction_and_fit_units_are_independent(self):
        request = text.parse(PROMPT, bindings=True)
        proposal = text.Proposal(POT, "draft", 0.99)
        self.assertIs(review.guard(request, proposal, text.vocabulary([request])), proposal)
        self.assertEqual(request, text.parse(PROMPT, bindings=True))
        self.assertEqual(POT.values["twist"], -65)
        positive = Program(POT.ops, {**POT.values, "twist": 65})
        for turn, graph in [
            ("-65°", POT),
            ("-65 deg CW", POT),
            ("clockwise by 65 degrees", POT),
            ("+65 degrees", positive),
            ("65° counterclockwise", positive),
            ("65° counter-clockwise", positive),
            ("65° counter clockwise", positive),
            ("65° anti-clockwise", positive),
            ("CCW 65 deg", positive),
        ]:
            with self.subTest(turn=turn):
                phrase = PROMPT.replace("65 deg clockwise", turn)
                self.assertEqual(check(phrase, graph).program, graph)
                other = POT if graph == positive else positive
                self.assertEqual(check(phrase, other).reason, "check-twist")
        for bad in (
            "+65° clockwise",
            "-65° counterclockwise",
            "65 degrees",
            "65 deg clockwise and ccw",
            "65 deg clockwise from rim to base",
            "65 deg clockwise viewed from below",
            "65 degrees clockwise by 65°",
            "65 degrees counter clockwise and clockwise",
            "- 65 deg counter-clockwise",
        ):
            phrase = PROMPT.replace("65 deg clockwise", bad)
            for graph in (POT, positive):
                self.assertEqual(check(phrase, graph).reason, "check-twist")

    def test_unrelated_saucer_position_does_not_reverse_the_twist(self):
        for turn in ("-65 degrees", "65 deg clockwise"):
            line = PROMPT.replace("65 deg clockwise", turn).replace("saucer,", "saucer underneath,")
            self.assertEqual(check(line, POT).program, POT)

    def test_clearance_is_converted_only_for_one_evidenced_quantity(self):
        for fit in (
            "radial gap 2 mm",
            "0.2 cm per side",
            "4mm clearance on diameter",
            "diametral clearance 0.4cm",
            "4mm diameter gap",
        ):
            with self.subTest(fit=fit):
                phrase = PROMPT.replace("diametral gap 0.4 cm", fit)
                self.assertEqual(check(phrase, POT).program, POT)
                doubled = Program(POT.ops, {**POT.values, "clearance": 4})
                self.assertEqual(check(phrase, doubled).reason, "check-saucer")
        for bad in (
            "gap 2mm",
            "radial gap 4mm",
            "diametral gap 2mm",
            "diametral gap per side 4mm",
            "diametral gap 4mm, radial",
            "4mm diametral gap and 2mm radial play",
            "radial 2 or 3mm",
        ):
            phrase = PROMPT.replace("diametral gap 0.4 cm", bad)
            self.assertIsNone(check(phrase, POT).program)

    def test_both_mechanical_families_require_a_stated_convention(self):
        ring = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=20, wall=4, height=10, tolerance=0.05, clearance=0.4),
        )
        sentence = (
            "Ring in a flush seat. OD 44mm, ID 20mm, height 10mm, radial wall 4mm, "
            "diametral clearance .4 mm, tolerance +/-.05 mm."
        )
        for phrase, graph in ((WORDS, SHAFT), (sentence, ring)):
            for gap in (".02cm radial clearance", "play on each side 0.2mm", "gap per side .2mm"):
                line = phrase.replace("diametral clearance .4 mm", gap)
                self.assertEqual(check(line, graph).program, graph)
            for label in ("radial clearance", "clearance per side", "gap", "radial diameter gap"):
                line = phrase.replace("diametral clearance", label)
                self.assertEqual(check(line, graph).reason, "check-fit")
            self.assertIsNone(check(phrase, swap(graph, "clearance", "tolerance")).program)

    def test_component_swaps_fail_even_with_the_same_length_multiset(self):
        for a, b in (("shell", "wall"), ("flange", "wall"), ("height", "span"), ("length", "span")):
            self.assertIsNone(check(WORDS, swap(SHAFT, a, b)).program)
        for label in ("floor", "base thickness", "bottom"):
            phrase = PROMPT.replace("floor", label)
            self.assertEqual(check(phrase, POT).program, POT)
            self.assertEqual(check(phrase, swap(POT, "wall", "floor")).reason, "check-planter")
        self.assertEqual(
            check(WORDS.replace("bushing wall", "radial bushing wall"), SHAFT).program, SHAFT
        )

    def test_no_bypass_of_previous_guards_or_asks(self):
        self.assertEqual(check(PROMPT + " No drain holes.", POT).program, POT)
        for extra in (" No saucer.", " Add a pocket.", " Add a handle.", " 2 mm.", " No ribs."):
            self.assertIsNone(check(PROMPT + extra, POT).program)
        self.assertIsNone(check(PROMPT + " ornamental.", POT, {"ornamental"}).program)
        for extra in (" Don't generate it.", " Hold off.", " Add feet.", " Add handles."):
            self.assertIsNone(check(PROMPT + extra, POT).program)
        request = text.parse(PROMPT, bindings=True)
        vocab = text.vocabulary([request])
        ask = text.Proposal(None, "missing-floor")
        self.assertIs(review.guard(request, ask, vocab), ask)
        weak = replace(ask, program=POT, reason="draft", confidence=0.4)
        self.assertIsNone(review.guard(request, weak, vocab).program)
