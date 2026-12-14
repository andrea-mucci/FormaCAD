import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts import schedule_challenge as challenge
from scripts.aperture_predict import BASE, T1
from scripts.detail_panel import binding


class ScheduleChallengeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "schedule").mkdir()
        (self.root / "models").mkdir()

    @staticmethod
    def original(t1=False):
        models = {k: "sha-" + k for k in (*BASE, T1)}
        return dict(
            models=models,
            policies={
                k: dict(numeric=["through_outline"] if k in BASE else [], edits={}) for k in models
            },
            predictor="predictor",
            specialist="classifier",
            panels=dict(dev="panel"),
            rule10=dict(passed=t1),
        )

    def test_exact_paired_boundary_significance_and_denominator(self):
        before = dict.fromkeys(range(1000), 0)
        after = {k: int(k < 15) for k in reversed(before)}
        result = challenge.rule9(before, after)
        self.assertTrue(result["passed"])
        self.assertEqual((result["gain_pp"], result["p"]), (1.5, 2**-15))
        after[0] = 0
        self.assertFalse(challenge.rule9(before, after)["passed"])
        self.assertEqual(challenge.rule9(before, before)["p"], 1.0)
        # Gain of 15, with far too many losses to pass the one-sided test.
        lhs = {k: int(k < 400) for k in before}
        rhs = {k: int(400 <= k < 815) for k in before}
        self.assertFalse(challenge.rule9(lhs, rhs)["passed"])
        for bad in (dict(after, missing=1), dict(after)):
            bad.pop(7)
            with self.assertRaises(ValueError):
                challenge.rule9(before, bad)
        after[0] = None
        with self.assertRaises(ValueError):
            challenge.rule9(before, after)

    def test_recorded_schedule_requires_actual_parent_and_cosine_decay(self):
        for parent, peak in ((None, 0.00035), ("verified", 0.000175)):
            history = [
                dict(step=i, lr=challenge.train_detail.cosine_rate(i, 37500, peak))
                for i in [1, *range(125, 37501, 125)]
            ]
            report = dict(
                schedule="warmup-cosine-zero",
                steps=37500,
                supervised_states=2400000,
                history=history,
            )
            if parent:
                report.update(parent_sha256=parent, earlier_presentations=2400000, peak_lr=peak)
            challenge.validate_schedule(report, parent)
            with self.assertRaises(ValueError):
                challenge.validate_schedule(report, "another")
            history[-1]["lr"] = peak
            with self.assertRaises(ValueError):
                challenge.validate_schedule(report, parent)

    def test_compare_every_tensor_including_shape_dtype_and_signed_zero(self):
        x = torch.tensor([1.0, 0.0])
        a = dict(value=x, scalar=x[0], shape=x, dtype=x, sign=x, absent=x)
        b = dict(
            value=x + 1e-7,
            scalar=x[0],
            shape=x[None],
            dtype=x.double(),
            sign=torch.tensor([1.0, -0.0]),
            extra=x,
        )
        self.assertEqual(
            challenge.tensor_comparison(a, a), dict(tensors=6, different=0, same_weights=True)
        )
        self.assertEqual(
            challenge.tensor_comparison(a, b), dict(tensors=7, different=6, same_weights=False)
        )

    def replication(self, *, changed=False, loss=1.0):
        original = self.original()
        label = BASE[0]
        path = self.root / "models" / (label + ".pt")
        copy = self.root / "schedule/replicas" / path.name
        copy.parent.mkdir()
        for i, out in enumerate((path, copy)):
            history = [dict(step=1, attempt=0, block_steps=1, lr=1e-4, loss=loss if i else 1.0)]
            summary = dict(seed=6001, microbatch=64, history=history, seconds=100 + i)
            torch.save(
                dict(summary=summary, weights={"w": torch.tensor([1.0 + i * int(changed)])}), out
            )
        parent = challenge.common.digest(path)
        original["models"][label] = parent
        frozen = dict(original=original, training="release", challenger="continued-" + label)
        return frozen, parent, copy

    @patch.object(challenge.raw, "load_model")
    @patch.object(challenge, "validate_schedule")
    def test_mismatch_requires_actual_copy_and_locks_untested_decision(self, *_):
        frozen, parent, copy = self.replication(changed=True)
        with self.assertRaises(ValueError):
            challenge.skip(self.root, frozen, create=True)
        proof = challenge.replica(self.root, BASE[0], frozen, parent, create=True)
        self.assertEqual(proof["different"], 1)
        self.assertEqual(proof["parent"], parent)
        self.assertEqual(proof["replica"], challenge.common.digest(copy))
        result = challenge.skip(self.root, frozen, create=True)
        self.assertFalse(result["tested"])
        self.assertIsNone(result["passed"])
        with patch.object(challenge, "plan", return_value=frozen):
            lock = challenge.select(self.root, frozen["original"])
            self.assertEqual(set(lock["allowed"]), {*BASE, T1})
            self.assertEqual(lock["rule9"], result)
            with self.assertRaises(ValueError):
                challenge.authorize_dev(self.root, frozen["challenger"], frozen["original"])
        copy.unlink()
        with self.assertRaises(ValueError):
            challenge.skip(self.root, frozen)

    @patch.object(challenge.raw, "load_model")
    @patch.object(challenge, "validate_schedule")
    def test_matching_history_and_tensors_ignore_telemetry_and_forbid_skip(self, *_):
        frozen, parent, _ = self.replication()
        proof = challenge.replica(self.root, BASE[0], frozen, parent, create=True)
        self.assertNotEqual(proof["parent"], proof["replica"])
        self.assertTrue(proof["same_weights"] and proof["same_history"])
        with self.assertRaises(ValueError):
            challenge.skip(self.root, frozen, create=True)

    @patch.object(challenge.raw, "load_model")
    @patch.object(challenge, "validate_schedule")
    def test_matching_weights_do_not_excuse_changed_loss_trace(self, *_):
        frozen, parent, _ = self.replication(loss=0.999)
        proof = challenge.replica(self.root, BASE[0], frozen, parent, create=True)
        self.assertTrue(proof["same_weights"])
        self.assertFalse(proof["same_history"])

    def test_budget_skip_is_unavailable_after_development_prediction(self):
        frozen = dict(original=self.original(), challenger="continued-" + BASE[0])
        path = self.root / "cost.json"
        path.write_text(json.dumps(dict(cap=8, shutdown=7, spent=6, next_cost=1, basis="pilot")))
        result = challenge.skip(self.root, frozen, create=True, evidence=path.name)
        self.assertFalse(result["tested"])
        self.assertIsNone(result["passed"])
        receipt = self.root / "predictions" / frozen["challenger"] / "dev.receipt"
        receipt.parent.mkdir(parents=True)
        receipt.touch()
        with self.assertRaises(ValueError):
            challenge.skip(self.root, frozen, evidence=path.name)

    def test_parent_policy_and_training_release_are_sealed_before_prediction(self):
        original = self.original()
        planned = self.root / "schedule/parents.json"
        with (
            patch.object(
                challenge.check_detail, "train_digest", return_value="training"
            ) as release,
            patch.object(challenge.select_specialist, "FAMILIES", {}),
        ):
            frozen = challenge.plan(self.root, original, create=True)
            self.assertTrue(planned.exists())
            self.assertEqual(frozen["challenger"], "continued-" + BASE[0])
            self.assertEqual(challenge.plan(self.root, original), frozen)
            release.return_value = "other"
            with self.assertRaises(ValueError):
                challenge.plan(self.root, original)
            release.return_value = "training"
            original["policies"][BASE[0]]["numeric"] = []
            with self.assertRaises(ValueError):
                challenge.plan(self.root, original)
        (self.root / "selection.json").touch()
        with self.assertRaises(ValueError):
            challenge.authorize_dev(self.root, "continued-" + BASE[0], original)

    def test_recount_uses_locked_parent_policy_and_rejects_changed_receipts(self):
        original = self.original()
        label = "continued-" + BASE[0]
        inputs = {str(i): str(1000 + i) for i in range(1000)}
        original["panels"]["dev"] = binding(inputs)
        frozen = dict(original=original, challenger=label)
        policy = original["policies"][BASE[0]]
        proof = dict(weights="new", predictor="predictor", selection=None)
        with patch.object(challenge.study, "inputs_for", return_value=(inputs, proof)):
            _, settings = challenge.config(
                self.root, label, "dev", policy, binding(frozen), "classifier"
            )
        receipt = binding(settings)
        files = {
            "dev.receipt": settings,
            "dev.hashes": dict.fromkeys(inputs, "fit"),
        }
        before = [dict(panel="dev", sha=v, complete=0) for v in reversed(list(inputs.values()))]
        predictions = [dict(sha=v) for v in inputs.values()]
        for k, sha in inputs.items():
            files[k + ".json"] = dict(
                panel="dev",
                sha=sha,
                prediction="fit",
                receipt=receipt,
                dependency=None,
                final=dict(complete=int(int(k) < 15)),
            )
        with (
            patch.object(challenge.study, "inputs_for", return_value=(inputs, proof)),
            patch.object(challenge.study, "rows_for", return_value=before),
            patch.object(challenge.study, "option", side_effect=lambda r, _: r),
            patch.object(challenge.raw, "full_rows", return_value=predictions),
            patch.object(challenge.common, "read_unique", side_effect=lambda p: files[p.name]),
            patch.object(
                challenge.common,
                "freeze",
                side_effect=lambda p, v: (p.touch(), files.update({p.name: v})),
            ),
            patch.object(challenge.common, "digest", return_value="fit"),
            patch.object(challenge, "fit") as fit,
        ):
            outcome = challenge.challenge(self.root, frozen, "new", workers=1)
            self.assertTrue(outcome["passed"])
            fit.assert_called_once_with(self.root, label, inputs, settings, 1)
            self.assertEqual(challenge.challenge(self.root, frozen, "new"), outcome)
            with self.assertRaises(ValueError):
                challenge.challenge(self.root, frozen, "other")
            files["0.json"]["receipt"] = "stale"
            with self.assertRaises(ValueError):
                challenge.challenge(self.root, frozen, "new")

    def selection(self, t1, passed, added=()):
        original = self.original(t1)
        first = "continued-" + challenge.family(original)[0]
        for label in added:
            (self.root / "models" / (label + ".pt")).touch()
        with (
            patch.object(challenge, "plan", return_value=dict(challenger=first)),
            patch.object(challenge, "checkpoint", side_effect=lambda root, name, *_: "sha-" + name),
            patch.object(challenge, "challenge", return_value=dict(passed=passed)),
        ):
            return challenge.select(self.root, original)

    def test_failed_challenge_keeps_all_p2_parents_and_ordinary_t1_only(self):
        lock = self.selection(False, False)
        self.assertEqual(set(lock["allowed"]), {*BASE, T1})
        self.assertEqual(lock["ordinary_only"], [T1])
        self.assertEqual(lock["allowed"][T1], ["test"])
        self.assertTrue(all(lock["allowed"][k] == ["test", "train", "shift"] for k in BASE))
        with self.assertRaises(ValueError):
            self.selection(False, False, ["continued-" + BASE[1]])

    def test_rule_10_requires_two_more_t1_seeds_and_shares_original_policy(self):
        with self.assertRaises(ValueError):
            self.selection(True, False)
        lock = self.selection(True, False, challenge.T1[1:])
        self.assertEqual(set(lock["allowed"]), set(challenge.T1))
        self.assertEqual(lock["ordinary_only"], [])
        self.assertTrue(all(lock["policies"][k] == lock["policies"][T1] for k in challenge.T1))
        longer = ["continued-" + m for m in challenge.T1]
        lock = self.selection(True, True, longer[1:])
        self.assertEqual(set(lock["allowed"]), set(longer))

    def test_budget_evidence_is_required_and_frozen_for_partial_continuation(self):
        longer = ["continued-" + m for m in BASE]
        with self.assertRaises(ValueError):
            self.selection(False, True, longer[1:2])
        record = self.root / "cost.json"
        body = dict(cap=8, shutdown=7, spent=5.0, next_cost=1.0, basis="timed pilot")
        record.write_text(json.dumps(body))
        with self.assertRaises(ValueError):
            challenge.omission(self.root, longer[2:], dict(passed=True), evidence=record.name)
        record.write_text(json.dumps(dict(body, spent=6.0)))
        challenge.omission(self.root, longer[2:], dict(passed=True), evidence=record.name)
        lock = self.selection(False, True)
        self.assertEqual(set(lock["allowed"]), {*longer[:2], BASE[2], T1})
        self.assertEqual(lock["omissions"]["omitted"], longer[2:])
        record.write_text(json.dumps(dict(body, spent=6.5)))
        with self.assertRaises(ValueError):
            self.selection(False, True)

    def test_skip_cannot_cherry_pick_seeds_or_replace_first_challenge(self):
        with self.assertRaises(ValueError):
            challenge.line_up(BASE, True, BASE)
        with self.assertRaises(ValueError):
            challenge.line_up(BASE, False, (BASE[0], BASE[2]))
        with self.assertRaises(ValueError):
            challenge.line_up(BASE, True, (*BASE, "continued-" + BASE[0], "continued-" + BASE[2]))

    def test_confirmation_does_not_infer_family_from_label_prefix(self):
        original = self.original()
        label = "continued-" + BASE[0]
        policy = original["policies"][BASE[0]]
        lock = dict(
            allowed={label: ["test", "shift"], T1: ["test"]},
            policies={label: policy},
            study="locked-source",
            specialist="classifier",
        )
        with (
            patch.object(challenge.select_specialist, "verify_lock", return_value=lock),
            patch.object(challenge.study, "inputs_for", return_value=({}, {})),
            patch.object(challenge, "fit") as fit,
        ):
            challenge.confirm(self.root, label, "shift", 1)
            self.assertEqual(fit.call_args.args[3]["numeric"], ["through_outline"])
            for name, split in ((T1, "shift"), (BASE[0], "test"), (label, "train")):
                with self.assertRaises(ValueError):
                    challenge.confirm(self.root, name, split, 1)
            fit.assert_called_once()
