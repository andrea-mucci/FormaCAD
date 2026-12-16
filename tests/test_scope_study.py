"""Reproducible review experiments without private assets or fitting."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from formacad.cli import design
from formacad.inspect import design_consensus as consensus
from formacad.kernel import design as kernel
from formacad.models import design_text as text
from scripts import check_dialogue as audit, dialogue_benchmark as study, train_assemblies
from scripts.check_shaft_swaps import shaft_twins


class ReferenceStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = study.panel(scope=True)
        cls.fresh = cls.panel[3672:]

    def test_release_and_policy_isolation(self):
        self.assertEqual(study._seeds(False, False, True), train_assemblies.SCOPE_SEEDS)
        self.assertEqual(study._prior_seeds(False, False, True), consensus.RELATION_SEEDS)
        self.assertTrue(set(consensus.SCOPE_SEEDS).isdisjoint(consensus.RELATION_SEEDS))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seeds, votes in ((consensus.RELATION_SEEDS, 3), (consensus.SCOPE_SEEDS, 2)):
                policy = dict(votes=votes, threshold=0.8, checkpoints={str(s): "" for s in seeds})
                study.write_once(root / "review.json", policy, False)
                with self.assertRaisesRegex(ValueError, "review metadata"):
                    consensus.load(root, scope=True)
                (root / "review.json").unlink()

    def test_frozen_boundary_and_whole_votes(self):
        self.assertEqual(len(self.panel), 4056)
        self.assertEqual(len(set(c.text for c in self.panel)), len(self.panel))
        self.assertEqual(sum(c.split == "pairs" for c in self.panel), 384)
        self.assertTrue(all(c.split == "fresh" for c in self.fresh))
        self.assertTrue(all(c.split != "fresh" for c in self.panel[:3672]))
        abstain = text.Proposal(None, "clarify")
        eligible = [[abstain] * 3] * 3672
        with self.assertRaisesRegex(ValueError, "development"):
            study.calibrate(self.panel[1:3673], eligible, scope=True)
        first = next(i for i, c in enumerate(self.panel) if c.target)
        draft = text.Proposal(self.panel[first].target, "draft", 0.9)
        eligible[first] = [draft, draft, abstain]
        policy = study.calibrate(self.panel[:3672], eligible, scope=True)
        self.assertEqual(policy, dict(votes=3, threshold=0.999))
        eligible[first] = [draft] * 3
        policy = study.calibrate(self.panel[:3672], eligible, scope=True)
        self.assertEqual(policy, dict(votes=3, threshold=0.9))

    def test_reference_cases_and_cluster_intervals(self):
        requests = study.queries(self.fresh, bindings=True)
        kept = deleted = 0
        for i in range(0, len(self.fresh), 2):
            kernel.validate(self.fresh[i].target)
            if self.fresh[i + 1].issue == "omission":
                if requests[i].numbers == requests[i + 1].numbers:
                    kept += 1
                else:
                    deleted += 1
        self.assertEqual((kept, deleted), (12, 52))
        self.assertEqual(len(shaft_twins(scope=True)), 48)
        twins = [(c, {}) for c in self.fresh if c.family in {"shaft", "planter"} and c.target]
        ci = study.clustered_interval([1, -1] * 72, twins, np.random.default_rng(42), scope=True)
        self.assertEqual(ci, [0.0, 0.0])
        fake = [(c, {}, dict(test=[text.Proposal(c.target, "draft")])) for c in self.fresh]
        result = audit._twins(fake, ["test"], scope=True)
        self.assertEqual(result["shaft"]["test"], dict(n=48, both=48, exchanged=48))

    def test_bushing_question_distinguishes_axial_references(self):
        for reason, label in (
            ("missing-height", "excluding the flange"),
            ("repeat-span", "housing length"),
            ("missing-shell", "housing"),
            ("repeat-wall", "bushing"),
        ):
            self.assertIn(label, design.clarification(reason, 0, shaft=True))
            self.assertNotIn(label, design.clarification(reason, 0))
        self.assertIn("excluding the flange", design.clarification("check-height", 1, shaft=True))
