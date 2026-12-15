"""Forward-only checks for extended text binding, validation, and study accounting."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from formacad.cli import design as cli
from formacad.data import design_schema
from formacad.kernel import design
from formacad.data.design_schema import Program
from formacad.eval import design_controls
from formacad.inspect import design_review
from formacad.models import design_text as text
from scripts import assembly_benchmark, design_benchmark, train_assemblies, train_design

PLATE = Program(("plate",), dict(length=62, width=113, thickness=9))
SHAFT = Program(
    ("shaft", "bushings", "housing", "spacer"),
    dict(
        diameter=20,
        length=128,
        wall=4,
        height=15,
        flange=3,
        clearance=0.4,
        tolerance=0.05,
        span=64,
        shell=6,
    ),
)
WORDS = (
    "A shaft in a housing, with 2 identical bushes and a spacer. "
    "Shaft diameter 2 cm, shaft length 128 mm, housing length 64 mm, "
    "flange thickness 3 mm, barrel length 15 mm, bushing wall 4 mm, "
    "housing wall 6 mm, diametral clearance .4 mm, tolerance .05 mm."
)


def check(sentence, program, unknown=()):
    request = text.parse(sentence)
    vocabulary = set(text.vocabulary([request])).difference(unknown)
    p = text.Proposal(program, "draft", 0.999)
    return design_review.guard(request, p, vocabulary, extended=True)


class AssemblyLanguage(unittest.TestCase):
    def test_require_named_axes_even_when_the_aggregate_lengths_match(self):
        for phrase in (
            "X 62mm, Y 11.3 cm",
            "113mm wide and 62 mm long",
            "width 113mm; length 62mm",
        ):
            prompt = "Thanks! Plate, " + phrase + ", thickness 9 mm."
            self.assertEqual(check(prompt, PLATE, {"thanks", "!"}).program, PLATE)
            swapped = Program(("plate",), dict(length=113, width=62, thickness=9))
            self.assertEqual(check(prompt, swapped).reason, "check-axes")
        for phrase in ("length 62mm, length 113mm", "62mm, 113mm", "X 62 mm, X 113 mm"):
            self.assertIsNone(check("Plate " + phrase + ", thickness 9mm", PLATE).program)

    def test_incomplete_unsupported_and_fixed_cardinality(self):
        self.assertEqual(check(WORDS, SHAFT).program, SHAFT)
        for malformed in (
            WORDS.replace("2 identical", "3 identical"),
            WORDS.replace("and a spacer", ""),
            WORDS.replace("15 mm", "15"),
            WORDS.replace("2 cm", "20 mm or 2 cm"),
            WORDS + " Include a bevel.",
            WORDS + " Include a flute.",
            WORDS.replace("spacer", "spacer without threads"),
        ):
            self.assertIsNone(check(malformed, SHAFT, {"flute"}).program)
        self.assertEqual(
            design_controls.parse(
                text.parse(WORDS.replace("2 identical", "two identical")), extended=True
            ).program,
            SHAFT,
        )

    @torch.inference_mode()
    def test_versioned_restore_padding_and_extended_decode(self):
        req = text.parse(WORDS)
        vocab = text.vocabulary([req])
        model = text.Designer(len(vocab), extended=True).eval()
        record = dict(
            schema=text.ASSEMBLY_SCHEMA,
            fields=design_schema.ASSEMBLY_FIELDS,
            ops=design_schema.ASSEMBLY_OPS,
            vocab=vocab,
            weights=model.state_dict(),
        )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sample.pt"
            torch.save(record, path)
            restored, _ = text.restore(path)
            direct = model(text.encode([req], vocab, len(req.tokens)))
            padded = restored(text.encode([req], vocab))
            torch.testing.assert_close(direct.operations, padded.operations, atol=3e-6, rtol=1e-5)
            torch.testing.assert_close(
                direct.roles, padded.roles[:, : len(req.tokens)], atol=3e-6, rtol=1e-5
            )
            record["schema"] = text.SCHEMA
            torch.save(record, path)
            with self.assertRaises(ValueError):
                text.restore(path)
        fields = (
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
        )
        roles = torch.zeros_like(direct.roles[0])
        for pos, field in zip(req.positions, fields, strict=True):
            roles[pos, model.roles.index(field)] = 1
        logits = [10 if op in SHAFT.ops else -10 for op in model.ops]
        self.assertEqual(text.decode(req, logits, roles, 0, extended=True).program, SHAFT)

    def test_every_request_survives_without_truncation(self):
        rows = list(assembly_benchmark.panel())
        self.assertEqual(len(rows), 2520)
        self.assertEqual(len({c.text for c in rows}), 2520)
        tokens = [text.parse(c.text, limit=text.INFERENCE_LIMIT) for c in rows]
        width = max(len(q.tokens) for q in tokens)
        self.assertGreater(width, text.MAX_LEN)
        self.assertEqual(text.encode(tokens[:1], list(text.SPECIAL), width).size(1), width)
        with self.assertRaises(ValueError):
            text.parse("word " * 193, limit=193)

    def test_field_metrics_include_withheld_cases(self):
        c = assembly_benchmark.Case("plate", "plate", "", "", PLATE)
        wrong = Program(("plate",), dict(length=113, width=62, thickness=9))
        r = dict(
            network=[
                design_benchmark.grade(text.Proposal(p, "test"), PLATE)
                for p in (None, PLATE, wrong)
            ],
            drawing=dict(edited=True),
        )
        stats = assembly_benchmark.metrics([(c, r)], "network")
        self.assertEqual(
            [stats[k] for k in ("n", "exact", "returned", "swaps", "edited")], [3, 1, 2, 1, 1]
        )
        self.assertEqual(stats["fields"]["length"], dict(n=3, exact=1, bound=2, absolute=51.0))

    def test_dimension_report_includes_controls_and_unassigned_fields(self):
        from scripts.check_assembly_language import dimension_tables

        fields = dict(length=dict(n=3, exact=1, bound=2, absolute=51.0))
        arms = {key: dict(fields=fields) for key in assembly_benchmark.ARMS}
        arms["constant"] = dict(fields=dict(length=dict(n=1, exact=0, bound=0, absolute=0.0)))
        case = dict(arms=arms, tokens=100, prior_unknown=5, unknown=2)
        table = dimension_tables(dict(complete=case, vocab=[230, 383]))
        lines = table.splitlines()[2:]
        self.assertEqual([line[2] for line in lines], list("abcdef"))
        self.assertIn("0/1, 0, —", lines[0])
        self.assertIn("1/3, 2, 25.5", lines[-1])
        self.assertIn("383 at 2.00%", lines[-1])

    def test_explicit_intent_before_export(self):
        proposal = text.Proposal(SHAFT, "draft", 0.999)
        words = WORDS.replace("barrel length", "bushing length without flange")
        self.assertEqual(cli.confirm_intent(text.parse(words), proposal), proposal)
        self.assertEqual(
            cli.confirm_intent(text.parse(words + " Without spacer."), proposal).reason,
            "unconfirmed-feature",
        )
        conflict = WORDS.replace(".4 mm", ".05 mm").replace("tolerance .05", "tolerance .4")
        self.assertEqual(cli.confirm_intent(text.parse(conflict), proposal).reason, "check-fit")
        self.assertIn("whole number", cli.clarification("missing-drains", 0))

    def test_unavailable_cross_family_features_and_adjacent_fit_clauses(self):
        ring = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=20, wall=4, height=10, tolerance=0.05, clearance=0.5),
        )
        proposal = text.Proposal(ring, "draft", 0.999)
        words = "A ring and seat. OD 44 mm, ID 20 mm, height 10 mm, wall 4 mm\ndiametral gap 0.5 mm\ntolerance 0.05 mm."
        self.assertEqual(cli.confirm_intent(text.parse(words), proposal), proposal)
        for extra in ("Flanged seat", "Add an end flange", "Include a spacer"):
            self.assertIsNone(cli.confirm_intent(text.parse(words + extra), proposal).program)

    def test_old_tray_migration_validates_before_and_after(self):
        source = Program(
            ("planter", "drain", "saucer"),
            dict(diameter=120, height=80, wall=4, floor=2, drains=5, bore=4, clearance=1),
        )
        legacy = design._graph(source, legacy=True)
        self.assertEqual(cli.revise(legacy, {"floor": 4}).values["floor"], 4)
        with self.assertRaises(ValueError):
            cli.revise(legacy, {"floor": 2.2})
        legacy["links"].pop()
        with self.assertRaises(ValueError):
            cli.revise(legacy, {"floor": 4})

    def test_local_fit_disabled_before_generation(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sys.argv", ["train_assemblies", "unused", "--temporary", "--train"]),
            patch.object(train_assemblies, "release") as make,
        ):
            with self.assertRaises(RuntimeError):
                train_assemblies.main()
            make.assert_not_called()
        self.assertEqual(train_design.schedule(120_000)["presentations"], 960000)
