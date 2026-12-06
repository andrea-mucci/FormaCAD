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
