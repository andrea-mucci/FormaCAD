"""Non-neural controls and Gen-69 scope checks on independent fixtures."""

import unittest

from formacad.data.design_requests import Example
from formacad.data.design_schema import Program
from formacad.eval.design_controls import retrieve
from formacad.inspect import design_binding_review, design_relations
from formacad.models import design_text as text
from scripts.check_shaft_labels import distinguish_insertion
from tests.test_assembly_language import SHAFT, WORDS
from tests.test_design_binding_review import POT, PROMPT, swap


def reviewed(sentence, graph, reviewer=design_relations):
    request = text.parse(sentence, bindings=True)
    vocab = text.vocabulary([request])
    proposal = text.Proposal(graph, "draft", 0.99)
    return reviewer.decide(request, [proposal] * 3, vocab, votes=3, threshold=0.8)


class ConventionControls(unittest.TestCase):
    def test_isolate_each_rule_while_sharing_neighbour_and_roles(self):
        item = Example(
            PROMPT,
            POT,
            ("diameter", "height", "wall", "floor", "ribs", "twist", "clearance"),
        )
        training = [text.parse(PROMPT)]
        queries = [
            text.parse(PROMPT.replace("65 deg clockwise", angle))
            for angle in (
                "60 deg clockwise",
                "60 deg counter-clockwise",
                "-60 deg",
                "+60 deg clockwise",
                "60 deg clockwise and CCW",
            )
        ]
        rows = retrieve([item], training, queries, conventions=True)
        self.assertEqual([row[:2] for row in rows], retrieve([item], training, queries))
        for i, (copied, aligned, directed, converted) in enumerate(rows):
            self.assertEqual(copied.program, POT)
            self.assertEqual(aligned.program.values["clearance"], 4)
            if i >= 3:
                self.assertIsNone(directed.program)
                self.assertIsNone(converted.program)
                continue
            self.assertEqual(aligned.program.values["twist"], -60 if i == 2 else 60)
            self.assertEqual(directed.program.values["clearance"], 4)
            self.assertEqual(converted.program.values["clearance"], 2)
            for draft in (directed, converted):
                self.assertEqual(draft.program.values["twist"], 60 if i == 1 else -60)

    def test_radial_wall_is_not_a_gap_and_fit_must_be_unambiguous(self):
        item = Example(
            WORDS,
            SHAFT,
            (
                "ignore",
                "diameter",
                "length",
                "span",
                "flange",
                "height",
                "wall",
                "shell",
                "clearance",
                "tolerance",
            ),
        )
        original = WORDS.replace("bushing wall", "radial bushing wall")
        queries = [
            text.parse(original.replace("diametral clearance .4 mm", gap))
            for gap in (".02 cm clearance per side", "gap .2 mm", "diametral gap per side .2 mm")
        ]
        results = retrieve([item], [text.parse(WORDS)], queries, conventions=True)
        self.assertEqual(results[0][-2].program.values["clearance"], 0.2)
        self.assertEqual(results[0][-1].program, SHAFT)
        for row in results[1:]:
            self.assertEqual(row[-1].reason, "check-fit")
        for item, source in (
            (item, text.parse(WORDS)),
            (Example("ask", None, ()), text.parse("ask")),
        ):
            (result,) = retrieve([item], [source], [text.parse("clarify")], conventions=True)
            self.assertEqual(len(result), 4)
            self.assertTrue(all(not p.program for p in result[1:]))


class ComponentReview(unittest.TestCase):
    def test_disambiguate_barrel_without_changing_graph_or_previous_policy(self):
        prompt = WORDS.replace("bushing wall", "bushing barrel wall")
        self.assertEqual(reviewed(prompt, SHAFT, design_binding_review).reason, "check-height")
        for phrase in ("bushing barrel wall", "wall of each barrel", "barrel wall thickness"):
            prompt = WORDS.replace("bushing wall", phrase)
            self.assertEqual(reviewed(prompt, SHAFT).program, SHAFT)
            for field in ("shell", "height", "flange"):
                self.assertIsNone(reviewed(prompt, swap(SHAFT, "wall", field)).program)
        incomplete = WORDS.replace("2 identical bushes and ", "").replace("bushing", "barrel")
        self.assertIsNone(reviewed(incomplete, SHAFT).program)
        for label in ("bushing housing wall", "bushing barrel wall length", "spacer tube wall"):
            self.assertIsNone(reviewed(WORDS.replace("bushing wall", label), SHAFT).program)

    def test_separate_sources_for_each_wall_even_if_their_values_are_equal(self):
        same = Program(SHAFT.ops, {**SHAFT.values, "shell": 4})
        wording = WORDS.replace("housing wall 6 mm", "housing wall 0.4 cm")
        self.assertEqual(reviewed(wording, same).program, same)
        self.assertIsNone(reviewed(wording.replace("housing wall", "bushing wall"), same).program)
        self.assertIsNone(reviewed(wording.replace("housing wall", ""), same).program)
        scoped = WORDS.replace("housing length 64 mm", "housing length 64 mm, wall 6 mm")
        scoped = scoped.replace(", housing wall 6 mm", "")
        self.assertEqual(reviewed(scoped, SHAFT).program, SHAFT)
        self.assertIsNone(reviewed(scoped.replace("64 mm,", "64 mm."), SHAFT).program)

    def test_validate_floor_label_and_deny_supported_terms_in_extra_features(self):
        prompt = PROMPT.replace("floor", "bottom wall thickness")
        self.assertEqual(reviewed(prompt, POT).program, POT)
        self.assertIsNone(reviewed(prompt, swap(POT, "wall", "floor")).program)
        for extra in (" Add a shoulder.", " Add a support pedestal.", " Give it cooling fins."):
            self.assertIsNone(reviewed(WORDS + extra, SHAFT).program)
        ask = text.Proposal(None, "missing-height")
        self.assertIs(design_relations.guard(text.parse(WORDS), ask, ()), ask)

    def test_explicit_exclusion_preserves_other_occurrences(self):
        prompt = WORDS.replace(" and a spacer", "") + " No spacer between the bushings."
        no_spacer = Program(SHAFT.ops[:-1], SHAFT.values)
        self.assertEqual(reviewed(prompt, no_spacer).program, no_spacer)
        self.assertIsNone(reviewed(prompt, SHAFT).program)
        self.assertIsNone(reviewed(prompt + " Add a spacer.", no_spacer).program)
        without = WORDS.replace("barrel length", "barrel length without the flange")
        self.assertEqual(reviewed(without, SHAFT).program, SHAFT)
        self.assertIsNone(reviewed(without + " Without flanges.", SHAFT).program)


class InsertionDiagnostic(unittest.TestCase):
    def test_only_the_reviewer_copy_gets_a_different_label(self):
        for clause in (
            "length of each bush inside the housing = 15 mm",
            "1.5 cm for length of the bushing within housing",
        ):
            original = text.parse(clause + "; axial length of the housing = 64 mm", bindings=True)
            marked = distinguish_insertion(original)
            self.assertEqual(marked.numbers, original.numbers)
            self.assertEqual(marked.positions, original.positions)
            self.assertEqual(original.tokens.count("length"), 2)
            tokens = list(original.tokens)
            tokens[tokens.index("length")] = "insertion"
            self.assertEqual(marked.tokens, tuple(tokens))

    def test_leave_incomplete_or_ambiguous_clauses_untouched(self):
        barrel = "length of each bush inside the housing"
        span = "housing length 64 mm"
        for prompt in (
            f"{barrel} 15 mm",
            f"{barrel} 15 mm; {span}; {span}",
            f"{barrel} 15 mm; {barrel} 16 mm; {span}",
            f"{barrel} 15; {span}",
            f"{barrel} 15 mm or 16 mm; {span}",
            f"{barrel} including flange 15 mm; {span}",
            f"change {barrel} to 15 mm; {span}",
        ):
            original = text.parse(prompt, bindings=True)
            self.assertIs(distinguish_insertion(original), original)

    def test_marking_preserves_the_veto_on_a_wrong_insertion(self):
        phrase = WORDS.replace("barrel length", "length of each bush inside the housing")
        original = text.parse(phrase, bindings=True)
        changed = distinguish_insertion(original)
        self.assertEqual(reviewed(phrase, SHAFT).reason, "check-span")
        vocab = text.vocabulary([original, changed])
        for length in (15, 17):
            graph = Program(SHAFT.ops, {**SHAFT.values, "height": length})
            draft = text.Proposal(graph, "draft", 0.9999)
            verdict = design_relations.decide(changed, [draft] * 3, vocab, votes=3, threshold=0.999)
            self.assertEqual(verdict.program, SHAFT if length == 15 else None)
