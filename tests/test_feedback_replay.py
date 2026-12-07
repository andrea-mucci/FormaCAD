"""Check historical orchestration without user inputs, fitting or external calls."""

from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import replay_feedback as replay


class HistoricalStages(unittest.TestCase):
    def test_protected_output_and_explicit_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                stage="train",
                parents=Path(tmp),
                reports=None,
                study=Path(tmp),
                authorize_training=False,
            )
            with self.assertRaises(ValueError):
                replay.replay(args)
            with self.assertRaises(ValueError):
                replay.outside_checkout(replay.ROOT / "results")
            self.assertEqual(replay.outside_checkout(Path(tmp)), Path(tmp))

    def test_cache_and_score_commands_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay.subprocess, "run") as run:
            folder = Path(tmp)
            args = Namespace(
                stage="cache",
                parents=folder,
                study=folder,
                reports=folder / "reports",
                workers=1,
                device="cpu",
            )
            replay.replay(args)
            self.assertIn("--fast", run.call_args.args[0])
            args.stage = "score"
            replay.replay(args)
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list[1:]:
                self.assertIn(replay.MODULES["eval"], call.args[0])
                self.assertNotIn(replay.MODULES["train"], call.args[0])
                self.assertTrue(call.kwargs["check"])
                self.assertTrue(call.kwargs["stdout"].closed)
            with self.assertRaises(FileExistsError):
                replay.replay(args)

    def test_verify_rejects_missing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                replay.verify(folder, folder, folder)


class RebuiltWeights(unittest.TestCase):
    def test_allow_only_run_accounting_and_require_identical_tensor_dtype_and_values(self):
        import torch
        from scripts.compare_feedback import compare_fit

        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "left", Path(tmp) / "right"
            base = dict(seconds=1.0, peak_allocated=100, seed=42, weights={"w": torch.ones(2)})
            torch.save(base, left)
            torch.save(dict(base, seconds=2.0, peak_allocated=200), right)
            self.assertEqual(compare_fit(left, right), 1)
            for change in (
                dict(seed=43),
                dict(weights={"w": torch.zeros(2)}),
                dict(weights={"w": torch.ones(2, dtype=torch.float64)}),
                dict(weights={}),
            ):
                torch.save(dict(base, **change), right)
                with self.assertRaises(ValueError):
                    compare_fit(left, right)
            with self.assertRaises(ValueError):
                compare_fit(left, left)


class DeterministicTraining(unittest.TestCase):
    def test_only_authorized_training_receives_flag(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay.subprocess, "run") as run:
            folder = Path(tmp)
            args = Namespace(
                stage="score",
                parents=folder,
                reports=None,
                study=folder,
                workers=1,
                device="cuda",
                deterministic=True,
                authorize_training=False,
                earlier=folder,
                prior=folder,
            )
            for stage in ("score", "verify"):
                args.stage = stage
                with self.assertRaises(ValueError):
                    replay.replay(args)
            args.stage = "train"
            with self.assertRaises(ValueError):
                replay.replay(args)
            run.assert_not_called()
            args.authorize_training = True
            replay.replay(args)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertIn("--deterministic", call.args[0])

    def test_strict_algorithms_and_workspace_in_fresh_interpreter(self):
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os
import torch
from formacad.models.train_feedback import configure_determinism
configure_determinism()
assert torch.are_deterministic_algorithms_enabled()
assert not torch.is_deterministic_algorithms_warn_only_enabled()
assert not torch.backends.cudnn.benchmark
assert torch.backends.cudnn.deterministic
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
""",
            ],
            check=True,
        )
