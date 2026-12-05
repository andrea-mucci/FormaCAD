import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from cadbench import model15 as m, model15_train as train


class SectionModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = m.load()

    def test_heads_and_contextual_pointers(self):
        headers = [
            "post",
            "horizontal slot",
            "vertical slot",
            "two round openings",
            "window",
            "boss",
        ]
        self.assertEqual(
            m.operations(self.net, headers),
            ["boss", "slot_x", "slot_y", "hole", "rectangle", "boss"],
        )
        self.assertEqual(m.counts(self.net, headers), [1, 1, 1, 2, 1, 1])
        self.assertEqual(m.reference(self.net, headers, "match first boss", range(6)), 0)
        self.assertEqual(m.reference(self.net, headers, "match previous boss", range(6)), 5)
        self.assertEqual(m.reference(self.net, headers, "follow the window", range(6)), 4)
        self.assertEqual(
            m.reference_scores(self.net, headers, "match previous boss", [0]), {0: 1.0}
        )

    def test_invalid_source_and_empty_mask(self):
        with self.assertRaisesRegex(ValueError, "candidates"):
            m.reference(self.net, ["post"], "match post", [-1])
        with self.assertRaisesRegex(ValueError, "outside"):
            m.batch(
                [
                    dict(
                        headings=["post", "window"],
                        references=[dict(phrase="match post", candidates=[0], source=1)],
                    )
                ],
                self.net.vocab,
            )
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No supervised"):
                m.finetune([dict(headings=["hole"])], Path(tmp) / "none.pt")

    def test_partial_losses_and_private_checkpoint(self):
        row = dict(
            headings=["boss", "window", "bore"],
            operations=[None, "rectangle", None],
            references=[
                dict(phrase="follow post", candidates=[0, 1], source=0),
                dict(phrase="match feature", candidates=[0, 1], source=None),
            ],
        )
        scores = train.evaluate(self.net, [row])
        self.assertEqual(scores["earlier_than_latest_eligible"]["total"], 1)
        self.assertEqual(scores["count"]["total"], 0)
        _, targets = m.batch([row], self.net.vocab)
        logits = [
            torch.zeros(1, 3, 6, requires_grad=True),
            torch.zeros(1, 3, 2, requires_grad=True),
            torch.zeros(1, 2, 3, requires_grad=True),
        ]
        m.objective(logits, targets).backward()
        self.assertFalse(logits[0].grad[0, 0].any())
        self.assertTrue(logits[0].grad[0, 1].any())
        self.assertIsNone(logits[1].grad)
        self.assertTrue(logits[2].grad[0, 0].any())
        self.assertFalse(logits[2].grad[0, 1].any())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.pt"
            adapted = m.finetune([row], path, epochs=1)
            self.assertEqual(
                m.operations(adapted, row["headings"]), m.operations(m.load(path), row["headings"])
            )
            self.assertTrue(torch.load(path, weights_only=True)["private"])
            self.assertTrue(torch.equal(adapted.count.weight, self.net.count.weight))
            with self.assertRaises(FileExistsError):
                m.finetune([row], path, epochs=1)

    def test_public_artifact_and_metrics(self):
        report = json.loads(train.REPORT.read_text())
        self.assertEqual(report["sha256"], hashlib.sha256(m.WEIGHTS.read_bytes()).hexdigest())
        self.assertFalse(torch.load(m.WEIGHTS, weights_only=True)["private"])
        self.assertEqual(report["parameters"], sum(p.numel() for p in self.net.parameters()))
        held = list(train.generate(report["held_rows"], held=True))
        self.assertEqual(report["scores"], train.evaluate_generated(self.net, held))
        self.assertTrue(all(len(r["candidates"]) > 1 for row in held for r in row["references"]))
