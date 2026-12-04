"""Encoder adaptation isolation, split guards and retained program decisions."""

from hashlib import sha256
import json
import unittest

import torch

from cadbench import human7_joint as joint


class Transfer(unittest.TestCase):
    def test_only_encoder_can_change(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        base, vocab = joint.w.load(joint.w.SMALL)
        before = {k: v.clone() for k, v in base.state_dict().items()}
        rows = [
            dict(text="round the rim", label="fillet", split="train"),
            dict(text="make a hole", label="hole", split="train"),
        ]
        with self.assertRaisesRegex(ValueError, "Training split"):
            joint.fit(base, vocab, [rows[0] | dict(split="test")], 1, True, 1)
        for update in (False, True):
            model = joint.fit(base, vocab, rows, 1, update, 1)
            changed = {
                k for k, v in model.program.state_dict().items() if not torch.equal(v, before[k])
            }
            self.assertEqual(bool(changed), update)
            self.assertTrue(all(k.startswith("encoder.") for k in changed))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in base.state_dict().items()))
            with self.assertRaisesRegex(ValueError, "Evaluation split"):
                joint.classify(model, vocab, rows)

    def test_unknown_words_and_padding(self):
        base, vocab = joint.w.load(joint.w.SMALL)
        model = joint.Classifier(base, False).eval()
        words = ["unfamiliar spelling", "a much longer example with more words"]
        ids, x, lengths = joint.encode(words, vocab)
        self.assertEqual(ids[0, 0].item(), 0)
        self.assertGreater(float(x[0, 0].norm()), 0)
        self.assertEqual(lengths.tolist(), [2, 7])
        with torch.inference_mode():
            alone = model(*joint.encode(words[:1], vocab))[0]
            batched = model(ids, x, lengths)[0]
        torch.testing.assert_close(alone, batched, rtol=1e-5, atol=1e-6)

    def test_published_decisions(self):
        for path, weights in [
            (joint.OUT, joint.w.WEIGHTS),
            (joint.OUT.with_name("joint-small.json"), joint.w.SMALL),
        ]:
            with self.subTest(weights=weights.name):
                self.check_decisions(json.loads(path.read_text()), weights)

    def check_decisions(self, report, weights):
        self.assertEqual(report["program_sha256"], sha256(weights.read_bytes()).hexdigest())
        self.assertEqual(
            report["manifest_sha256"], sha256(joint.human7.OUT.read_bytes()).hexdigest()
        )
        self.assertEqual(report["train"], 196)
        manifest = json.loads(joint.human7.OUT.read_text())
        self.assertEqual(
            [(r["seed"], r["update_encoder"]) for r in report["runs"]],
            [(seed, update) for seed in joint.SEEDS for update in (False, True)],
        )
        for run in report["runs"]:
            if not run["update_encoder"]:
                self.assertEqual(run["after"], report["before"])
            for split, n in [("test", 28), ("external", 21), ("occt_test", 23)]:
                group = run["language"][split]
                refs = {
                    r["text_sha256"]: r["label"] for r in manifest["rows"] if r["split"] == split
                }
                self.assertEqual(set(group["predictions"]), set(refs))
                self.assertEqual(group["total"], n)
                self.assertEqual(
                    group["correct"], sum(v == refs[k] for k, v in group["predictions"].items())
                )
            for suite in ("orders", "wording"):
                group = run["after"][suite]
                self.assertEqual(group["total"], 64)
                for key in ("raw", "exact"):
                    self.assertEqual(group[key] + len(group[key + "_misses"]), 64)
                self.assertTrue(set(group["raw_misses"]) <= set(group["exact_misses"]))
