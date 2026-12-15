"""Forward-only policy, intent and calibration checks. No fitting."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from formacad.cli import design
from formacad.data.design_schema import Program
from formacad.inspect import design_consensus as review
from formacad.models import design_text as text
from scripts import assembly_benchmark, dialogue_benchmark, train_assemblies
from tests.test_assembly_language import PLATE, SHAFT, WORDS

DRAWING = "Plate\nwidth 11.3 cm\nlength 62 mm\nthickness 9 mm"


def check(prompt, graph, unknown=()):
    q = text.parse(prompt, clauses=True)
    vocab = set(text.vocabulary([q])).difference(unknown)
    p = text.Proposal(graph, "draft", 0.99)
    return review.decide(q, [p, p, p], vocab, votes=2, threshold=0.95)


class TestConsensus(unittest.TestCase):
    def test_preprocessing_is_versioned(self):
        drawing = text.parse(DRAWING, clauses=True)
        self.assertEqual(drawing, text.parse(DRAWING.replace("\n", ";")))
        self.assertEqual(drawing, text.parse(DRAWING.replace("\n", "\r\n\n"), clauses=True))
        self.assertEqual(text.parse(DRAWING), text.parse(DRAWING.replace("\n", " ")))
        self.assertEqual(check(DRAWING, PLATE).program, PLATE)
        swapped = Program(PLATE.ops, dict(width=62, length=113, thickness=9))
        self.assertIsNone(check(DRAWING, swapped).program)
        self.assertEqual(review.SEEDS, train_assemblies.CLAUSE_SEEDS)

    def test_exclusions_are_local_and_must_be_consistent(self):
        self.assertEqual(check(DRAWING + "\nNo corner holes", PLATE).program, PLATE)
        for extra in (
            "No corner holes, drill a corner hole.",
            "No corner holes here",
            "No spacer",
            "No rectangular outline",
            "Add a saucer",
            "Add a mounting flange",
        ):
            self.assertIsNone(check(DRAWING + "\n" + extra, PLATE).program)
        self.assertIsNone(check(DRAWING + "\nwith ribs", PLATE, {"ribs"}).program)
        self.assertIsNone(check(DRAWING + "\nwith an ornament", PLATE, {"ornament"}).program)
        self.assertIsNone(check(WORDS + " No spacer.", SHAFT).program)

    def test_local_fit_and_components(self):
        self.assertEqual(check(WORDS, SHAFT).program, SHAFT)
        for a, b in (("wall", "shell"), ("height", "span"), ("clearance", "tolerance")):
            v = SHAFT.values
            changed = Program(SHAFT.ops, {**v, a: v[b], b: v[a]})
            self.assertIsNone(check(WORDS, changed).program)
        self.assertIsNone(check(WORDS.replace("diametral", "radial"), SHAFT).program)
        self.assertIsNone(check(WORDS.replace("clearance", "interference"), SHAFT).program)

    def test_whole_graph_only_and_decisive_confidence(self):
        raw = text.Proposal(PLATE, "draft", 0.999)
        weak = replace(raw, confidence=0.93)
        other = replace(raw, program=SHAFT)
        ask = text.Proposal(None, "clarify")
        self.assertEqual(review.vote([other, raw, weak], votes=2, threshold=0.9), weak)
        self.assertIsNone(review.vote([other, raw, weak], votes=2, threshold=0.95).program)
        self.assertIsNone(review.vote([raw, raw, ask], votes=3, threshold=0.95).program)
        self.assertIsNone(review.vote([raw, other, ask], votes=2, threshold=0.8).program)
        with self.assertRaises(ValueError):
            review.vote([raw, raw], votes=2, threshold=0.8)

    def test_development_only_and_infeasible_gate(self):
        n = dialogue_benchmark.DEV
        case = assembly_benchmark.Case("ordinary", "plate", "", DRAWING, PLATE)
        fresh = replace(case, split="fresh")
        p = text.Proposal(PLATE, "draft", 0.95)
        proposals = [[p] * 3] * n
        self.assertEqual(
            dialogue_benchmark.calibrate([case] * n, proposals), dict(votes=3, threshold=0.95)
        )
        with self.assertRaises(ValueError):
            dialogue_benchmark.calibrate([case] * (n - 1) + [fresh], proposals)
        bad = [[replace(p, program=SHAFT, confidence=1.0)] * 3] * n
        self.assertEqual(
            dialogue_benchmark.calibrate([case] * n, bad), dict(votes=3, threshold=1.01)
        )

    def test_checkpoint_set_and_version_are_bound(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            policy = dict(votes=2, threshold=0.95, checkpoints={})
            for seed in review.SEEDS:
                data = str(seed).encode()
                (folder / f"{seed}.pt").write_bytes(data)
                policy["checkpoints"][str(seed)] = hashlib.sha256(data).hexdigest()
            (folder / "review.json").write_text(json.dumps(policy))

            def loader(path):
                return object(), dict(
                    schema=text.CLAUSE_SCHEMA,
                    vocab=["z"],
                    metrics=dict(seed=int(path.stem), training="release"),
                )

            with patch.object(text, "restore", side_effect=loader):
                self.assertEqual(len(review.load(folder)[0]), 3)
                f = folder / "prompt"
                f.write_text(DRAWING)
                with self.assertRaises(ValueError):
                    design.generate(f, folder / "6700.pt")
                (folder / "6700.pt").write_bytes(b"edited")
                with self.assertRaises(ValueError):
                    review.load(folder)

    def test_training_cannot_start_without_worker(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "sys.argv", ["train_assemblies", "--clauses", "--temporary", "--train", "unused"]
            ),
            patch.object(train_assemblies, "release") as make,
        ):
            with self.assertRaises(RuntimeError):
                train_assemblies.main()
            make.assert_not_called()


class ClearanceConvention(unittest.TestCase):
    def test_explicit_radius_and_diameter_contradictions(self):
        for label in ("gap per side", "clearance on each side", "gap radially"):
            self.assertEqual(
                check(WORDS.replace("diametral clearance", label), SHAFT).reason, "check-fit"
            )
        self.assertEqual(
            check(WORDS.replace("bushing wall", "radial bushing wall"), SHAFT).program, SHAFT
        )
        ring = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=20, wall=4, height=10, tolerance=0.05, clearance=0.6),
        )
        ring_request = "Ring and flush seat. OD 44 mm, ID 20 mm, height 10 mm, radial wall 4 mm, gap per side 0.6 mm, tolerance .05 mm"
        self.assertEqual(check(ring_request, ring).reason, "check-fit")
        pot = Program(
            ("planter", "saucer"), dict(diameter=110, height=150, wall=3, floor=6, clearance=2)
        )
        words = "Planter OD 110 mm, height 150 mm, wall 3 mm, floor 6 mm, saucer with diametral gap 2 mm."
        self.assertEqual(check(words, pot).reason, "check-saucer")
        self.assertEqual(check(words.replace("diametral", "radial"), pot).program, pot)
        self.assertIn("radial", design.clarification("check-saucer", 0))
