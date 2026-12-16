"""Check occurrence identity, local evidence and downstream vetoes without a model."""

from dataclasses import replace
import unittest

from formacad.inspect import design_measurements as review, design_scope
from formacad.models import design_text as text


def parse(sentence):
    return text.parse(sentence, limit=text.INFERENCE_LIMIT, bindings=True)


def plate(clause, *, prefix="", suffix="", order=("ignore", "width")):
    request = parse(f"{prefix}Plate. Length 100mm; {clause}; thickness 8mm.{suffix}")
    roles = ("length", *order, "thickness")
    draft = text.assemble(request, ("plate",), roles, 0.99)
    return request, draft


def guard(request, proposal, **options):
    # Include even harmful words in the vocabulary. No veto depends on an OOV accident.
    return review.guard(request, proposal, text.vocabulary([request]), **options)


class MeasurementTest(unittest.TestCase):
    def test_exact_replacements_in_both_orders_preserve_legacy_guard(self):
        for clause, roles, statuses in (
            ("replace width 50mm with width 60mm", ("ignore", "width"), ("superseded", "active")),
            ("width 60mm supersedes width 50mm", ("width", "ignore"), ("active", "superseded")),
            ("use width 60mm, not width 50mm", ("width", "ignore"), ("active", "superseded")),
            ("omit width 50mm and use width 60mm", ("ignore", "width"), ("superseded", "active")),
        ):
            with self.subTest(clause=clause):
                req, draft = plate(clause, order=roles)
                original = req.numbers
                self.assertIsNone(design_scope.guard(req, draft, text.vocabulary([req])).program)
                self.assertIs(guard(req, draft), draft)
                self.assertEqual(draft.program.values["width"], 60)
                rows = review.trace(req, draft)
                self.assertEqual(tuple(row["number"] for row in rows), original)
                self.assertEqual(tuple(row["token"] for row in rows), req.positions)
                self.assertEqual(
                    [row["field"] for row in rows], ["length", "width", "width", "thickness"]
                )
                self.assertEqual([row["unit"] for row in rows], ["mm"] * 4)
                self.assertEqual([row["role"] for row in rows], list(draft.roles))
                self.assertEqual([row["status"] for row in rows], ["active", *statuses, "active"])

    def test_occurrence_not_value_and_whole_vote(self):
        req, draft = plate("replace width 100mm with width 60mm")
        self.assertIs(guard(req, draft), draft)
        for roles in (
            (),
            ("length",),
            ("ignore", "length", "width", "thickness"),
            ("length", "width", "ignore", "thickness"),
        ):
            self.assertIsNone(guard(req, draft, roles=roles).program)
        stale = text.assemble(req, ("plate",), ("length", "width", "ignore", "thickness"), 1)
        self.assertIsNone(guard(req, stale).program)
        self.assertIsNone(guard(req, stale, roles=draft.roles).program)
        veto = replace(draft, roles=())
        votes = dict(votes=3, threshold=0.8)
        vocab = text.vocabulary([req])
        self.assertEqual(review.decide(req, [draft] * 3, vocab, **votes).program, draft.program)
        self.assertIsNone(review.decide(req, [draft, draft, veto], vocab, **votes).program)
        self.assertIsNone(guard(req, replace(draft, confidence=0.81)).program)
        blocked = text.Proposal(None, "clarify")
        self.assertIs(guard(req, blocked), blocked)

    def test_no_extra_exemptions_or_semantic_repairs(self):
        for clause in (
            "replace length 50mm with width 60mm",
            "change width 5cm to width 60mm",
            "replace width 50 with width 60mm",
            "replace width 50deg with width 60mm",
            "replace width ±50mm with width 60mm",
            "replace width 50mm with 60mm",
            "replace width 60mm with width 60mm",
            "require width 50mm as well as width 60mm",
            "do not replace width 50mm with width 60mm",
            "replace width 50mm with width 60mm?",
            "replace width 50mm with width 60mm. Both values are mandatory",
            "replace width 50mm with width 60mm. The previous width still stands",
            "replace width 50mm with width 60mm. Withdraw the width",
            "replace width 50mm with width 60mm. Add a slot",
        ):
            with self.subTest(clause=clause):
                req, draft = plate(clause)
                self.assertIsNone(guard(req, draft).program)
        req, draft = plate("replace width 50mm with width 60mm", suffix=" 7mm.")
        self.assertIsNone(guard(req, replace(draft, roles=(*draft.roles, "ignore"))).program)
        req, draft = plate(
            "replace width 50mm with width 60mm",
            suffix=" Replace thickness 8mm with thickness 7mm.",
        )
        self.assertIsNone(guard(req, draft).program)
        req, draft = plate("replace width 50mm with width 700mm")
        self.assertEqual(guard(req, draft).reason, "invalid-design")

    def test_withdrawal_names_only_a_unique_open_field(self):
        for clause in (
            "withdraw width 60mm",
            "width 60mm. Withdraw the width",
            "width 60mm is wrong, replacement pending",
            "I wrote width 60mm. Leave that dimension open",
            "width 60mm is withdrawn",
            "do not use width 60mm",
            "width 60mm is now undecided",
            "omit the original width 60mm",
        ):
            req, draft = plate(clause, order=("width",))
            for proposal in (draft, text.Proposal(None, "clarify")):
                self.assertEqual(guard(req, proposal).reason, "missing-width")
                self.assertEqual(review.trace(req, proposal)[1]["status"], "withdrawn")
        for clause in (
            "withdraw width 50mm. Width 60mm",
            "withdraw width 50mm. Withdraw width 60mm",
        ):
            req, draft = plate(clause)
            self.assertEqual(guard(req, draft).reason, "conflicting-instructions")
        req, draft = plate("width 60mm is confirmed", order=("width",))
        self.assertIs(guard(req, draft), draft)

    def test_fit_requires_same_scope_units_and_basis(self):
        for original in (
            "radial clearance at the fit 0.2mm",
            "diametral clearance at the fit 0.2mm",
            "radial clearance 0.2mm",
            "clearance at the fit 0.2mm",
        ):
            req = parse(
                "Ring and seat. Ring OD 40mm; ring ID 20mm; common height 12mm; seat wall 4mm; "
                f"replace {original} with radial clearance at the fit 0.3mm; "
                "tolerance per mating diameter ±0.02mm."
            )
            draft = text.assemble(
                req,
                ("ring", "seat"),
                ("diameter", "bore", "height", "wall", "ignore", "clearance", "tolerance"),
                1,
                basis="radial",
            )
            self.assertEqual(draft.program.values["clearance"], 0.6)
            if original == "radial clearance at the fit 0.2mm":
                self.assertIs(guard(req, draft), draft)
                wrong = text.assemble(req, draft.program.ops, draft.roles, 1, basis="diametral")
                self.assertIsNone(guard(req, wrong).program)
            else:
                self.assertIsNone(guard(req, draft).program)

    def test_twist_needs_consistent_explicit_direction(self):
        for old in ("30deg clockwise", "30deg counterclockwise", "+30deg clockwise", "30deg"):
            req = parse(
                "Planter with spiral ribs. Pot OD 80mm; height 90mm; side wall 3mm; "
                f"floor 5mm; rib count 8; replace twist {old} with twist 50deg clockwise."
            )
            roles = ("diameter", "height", "wall", "floor", "ribs", "ignore", "twist")
            draft = text.assemble(req, ("planter", "spiral"), roles, 1, direction="clockwise")
            self.assertEqual(guard(req, draft).program is not None, old == "30deg clockwise")

    def test_count_is_not_a_length(self):
        for old in ("6", "6mm", "6.5", "-6"):
            req = parse(
                "Planter with spiral ribs. Pot OD 80mm; height 90mm; side wall 3mm; "
                f"floor 5mm; replace rib count {old} with rib count 8; twist +50deg."
            )
            roles = ("diameter", "height", "wall", "floor", "ignore", "ribs", "twist")
            draft = text.assemble(req, ("planter", "spiral"), roles, 1)
            self.assertEqual(guard(req, draft).program is not None, old == "6")
            if old == "6":
                self.assertEqual(review.trace(req, draft)[4]["unit"], "count")

    def test_fixed_cardinality_and_insertion_datum(self):
        for old in ("bushing insertion depth", "bushing length", "housing length"):
            req = parse(
                "Centered shaft in a housing, 2 matching flanged bushes facing out. "
                "Shaft diameter 18mm; shaft length 120mm; bushing wall 2.5mm; "
                f"replace {old} 18mm with bushing insertion depth 15mm; "
                "flange thickness 3mm; housing length 80mm; housing wall 4mm; "
                "diametral clearance at both fits 0.5mm; tolerance per mating diameter ±0.05mm."
            )
            roles = (
                "ignore",
                "diameter",
                "length",
                "wall",
                "ignore",
                "height",
                "flange",
                "span",
                "shell",
                "clearance",
                "tolerance",
            )
            draft = text.assemble(req, ("shaft", "bushings", "housing"), roles, 1)
            self.assertEqual(
                guard(req, draft).program is not None, old == "bushing insertion depth"
            )
            if old == "bushing insertion depth":
                self.assertEqual(review.trace(req, draft)[0]["status"], "fixed")
                self.assertEqual(review.trace(req, draft)[4]["status"], "superseded")

    def test_only_a_detached_greeting_relaxes_vocabulary(self):
        for prefix, suffix, accepted in (
            ("Good morning, ", "", True),
            ("Good morning ", "", False),
            ("Good morning, ", " Morning.", False),
            ("", " Greetings.", False),
            ("Good morning, ", " Add fins.", False),
            ("Greetings! ", " Add flibber.", False),
        ):
            req, draft = plate("width 60mm", order=("width",), prefix=prefix, suffix=suffix)
            vocab = set(text.vocabulary([req])) - {"good", "morning", "greetings", "flibber"}
            self.assertEqual(review.guard(req, draft, vocab).program is not None, accepted)
