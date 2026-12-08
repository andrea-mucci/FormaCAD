"""Use tiny fake captures only. No confirmation inference is executed."""

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import temporary_test as temporary

check = temporary.check


class TemporaryConfirmation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.panel = self.root / "eval" / "panel"
        self.panel.mkdir(parents=True)
        (self.panel / "dev-example.npz").write_bytes(b"untouched")
        self.capture = self.panel / "test-example.npz"
        self.capture.write_bytes(b"synthetic")
        self.weights = self.root / "models" / "C-96000-5701.pt"
        self.weights.parent.mkdir()
        self.weights.write_bytes(b"fixture")
        self.enterContext(
            patch.object(check, "panel_names", side_effect=lambda split: [split + "-example"])
        )
        self.args = dict(root=self.root, workers=1, arm="C12", count=96000, selection="1" * 64)

    def invoke(self, action, **kw):
        return temporary.run(action=action, **(self.args | kw))

    def test_prepare_and_inspect_never_score_or_emit_manifest(self):
        record = temporary.evidence(
            "1" * 64, "C12", 96000, None, {"test-example": check.digest(self.capture)}, None
        )
        with patch.object(check, "pooled", return_value=[]) as pool:
            self.assertEqual(self.invoke("prepare"), record)
            fn, jobs, _, init = pool.call_args.args
            self.assertIs(fn, check.prepare_one)
            self.assertIs(init, check.warm)
            self.assertEqual({label for _, label, _ in jobs}, {"test", "held", "audit", "extra"})
            self.assertEqual(
                self.invoke("inspect", seed=5701)["weights"], check.digest(self.weights)
            )
            pool.assert_called_once()
        self.assertEqual(list((self.root / "eval").iterdir()), [self.panel])
        self.assertEqual((self.panel / "dev-example.npz").read_bytes(), b"untouched")

    def test_immutable_selection_lock_and_receipt_before_dispatch(self):
        record = self.invoke("inspect", seed=5701)
        token = temporary.digest_json(record)
        with patch.object(check, "pooled") as pool:
            for override in (dict(arm="C6"), dict(selection="2" * 64), dict(count=192000)):
                with self.assertRaises(ValueError):
                    self.invoke("inspect", **override)
            for seed, receipt in ((5701, None), (5701, "wrong"), (5700, token)):
                with self.assertRaises(ValueError):
                    self.invoke("score", seed=seed, receipt=receipt)
            for path in (self.capture, self.weights):
                data = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "reservation"):
                    self.invoke("score", seed=5701, receipt=token)
                path.write_bytes(data)
            with patch.object(temporary, "source_hashes", return_value={}):
                with self.assertRaisesRegex(ValueError, "reservation"):
                    self.invoke("score", seed=5701, receipt=token)
            with (self.root / "scores" / "C12-96000-5701-test.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    self.invoke("score", seed=5701, receipt=token)
            pool.assert_not_called()

    def test_resume_after_preclaim_interruption_never_reenters_inference(self):
        token = temporary.digest_json(self.invoke("inspect", seed=5701))

        def serial(fn, jobs, workers, init, args):
            self.assertIs(init, check.initialize)
            self.assertEqual(args, (self.weights, 12))
            return map(fn, jobs)

        def score():
            return self.invoke("score", seed=5701, receipt=token)

        with patch.object(check, "pooled", serial):
            with patch.object(check, "score_one", side_effect=RuntimeError("power loss")):
                with self.assertRaisesRegex(RuntimeError, "power loss"):
                    score()
            with (
                patch.object(check, "cool"),
                patch.object(check, "read", side_effect=lambda *a: ({"truth": None}, {}, {})),
                patch.object(check.deadline, "bounded") as native,
            ):
                self.assertEqual(score(), dict(completed=1))
                self.assertEqual(score(), dict(completed=1))
                native.assert_not_called()
            output = self.root / "scores" / "C12-96000-5701-test"
            row = check.read_unique(output / "test-example.json")
            self.assertEqual(row["failure"], "interrupted")
            self.assertEqual(set(row["scores"]), set("ef"))
            output.rename(self.root / "lost")
            with self.assertRaisesRegex(ValueError, "lost reserved"):
                score()

    def test_controls_use_test_retrieval_without_learned_dispatch(self):
        token = temporary.digest_json(self.invoke("inspect"))
        neighbor = [["box", 2, 3, 4], ["move", 0, 0, 0]]
        with (
            patch.object(check, "retrieve", return_value={"test-example": neighbor}) as retrieve,
            patch.object(check, "pooled", return_value=[{}]) as pool,
        ):
            with self.assertRaises(ValueError):
                self.invoke("base")
            retrieve.assert_not_called()
            self.assertEqual(self.invoke("base", receipt=token), dict(completed=1))
            self.assertEqual(retrieve.call_args.args[2], "test")
            fn, jobs, _, _, args = pool.call_args.args
            self.assertIs(fn, check.score_one)
            self.assertEqual(args, (None, None))
            job = next(jobs)
            self.assertEqual(job[1].name, "base-test")
            self.assertEqual(job[-2:], (True, neighbor))
