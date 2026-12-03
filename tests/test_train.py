"""Training correctness tests with no GPU or external data required."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from cadbench.train import Decoder, SHAPES, parse, run, stream


class TrainingTests(unittest.TestCase):
    def test_target_shape_without_allocating_weights(self):
        with torch.device("meta"):
            model = Decoder(SHAPES["target"], 2048)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 97536768)

    def test_future_tokens_do_not_change_prefix(self):
        torch.manual_seed(3)
        model = Decoder(SHAPES["smoke"], 32).eval()
        original = stream(4, 32)[None, :]
        changed = original.clone()
        changed[:, 16:] = 0
        with torch.no_grad():
            torch.testing.assert_close(model(original)[:, :16], model(changed)[:, :16])

    def test_replay_and_exact_partial_token_accounting(self):
        with tempfile.TemporaryDirectory() as out:
            args = parse(
                [
                    "--tokens",
                    "137",
                    "--output",
                    out,
                    "--context",
                    "32",
                    "--accumulation",
                    "2",
                    "--threads",
                    "1",
                ]
            )
            r = run(args)
            self.assertEqual(r, json.loads((Path(out) / "summary.json").read_text()))
            self.assertEqual((r["steps"], r["tokens"], r["excluded_warmup_tokens"]), (2, 137, 128))
            self.assertGreater(r["tokens_per_second"], 0)
            self.assertTrue(r["checkpoint_verified"])
            self.assertGreater(r["checkpoint"]["bytes"], 0)
            self.assertFalse((Path(out) / "checkpoint.pt").exists())
            with self.assertRaises(FileExistsError):
                run(args)

    def test_saved_weights_change_after_training(self):
        with tempfile.TemporaryDirectory() as out:
            args = parse(
                [
                    "--tokens",
                    "64",
                    "--output",
                    out,
                    "--threads",
                    "1",
                    "--keep-checkpoint",
                    "--warmup",
                    "0",
                ]
            )
            torch.manual_seed(args.seed)
            initial = Decoder(SHAPES["smoke"], 64).embed.weight.detach().clone()
            run(args)
            state = torch.load(Path(out) / "checkpoint.pt", weights_only=True)
            self.assertFalse(torch.equal(initial, state["model"]["embed.weight"]))
            self.assertEqual(state["cursor"], 64)
            self.assertTrue(state["optimizer"]["state"])

    def test_byte_stream_is_reproducible(self):
        self.assertTrue(torch.equal(stream(3), stream(3)))
        self.assertFalse(torch.equal(stream(3), stream(7)))
