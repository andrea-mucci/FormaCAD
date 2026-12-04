"""Synthetic consent-form fixtures only. No volunteer records or released fits."""

from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cadbench import human13_intake as intake
from tests.test_human12 import response


class PrivateIntake(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "train"
        self.test = self.root / "test"
        self.train.write_text(json.dumps(response("train-4", "FixtureA")))
        self.test.write_text(json.dumps(response("test-4", "FixtureB")))

    def test_permissions_and_normalized_replay(self):
        record = json.loads(self.train.read_text())
        with self.assertRaisesRegex(ValueError, "Review consent"):
            intake.compare([self.train], [self.test], output=self.root / "private")
        with patch.object(intake.model13, "validate_labels", return_value={}):
            with self.assertRaisesRegex(ValueError, "normalized"):
                intake.validate(record, "train")
        record["submission"]["consent_local_use"] = False
        with self.assertRaisesRegex(ValueError, "permission"):
            intake.validate(record, "train")
        with self.assertRaisesRegex(ValueError, "assigned"):
            intake.validate(json.loads(self.test.read_text()) | dict(split="train"), "test")

    def test_normalization_overlap_and_writers(self):
        with (
            patch.object(intake, "public", return_value=[]),
            patch.object(intake.model13_train, "training", return_value=[]),
        ):
            record = json.loads(self.test.read_text())
            self.test.write_text(json.dumps(record | dict(author="fixturea")))
            with self.assertRaisesRegex(ValueError, "crosses"):
                intake.collect([self.train], [self.test])
            # Glue removal makes distinct strings the same input to Gen-13.
            raw = json.loads(self.train.read_text())["submission"]["text"]
            self.test.write_text(json.dumps(record | dict(text="Please " + raw)))
            with self.assertRaisesRegex(ValueError, "tokenization"):
                intake.collect([self.train], [self.test])

    def test_private_smoke(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(intake.model13.m.load.cache_clear)
        public_rows = list(islice(intake.model13_train.training(), 2))
        real = intake.model13_train.train

        def tiny(path, extra):
            self.assertEqual(len(extra), 1)
            self.assertEqual(set(extra[0]), {"text", "request", "spans"})
            real(path, extra, epochs=1)

        output = self.root / "private"
        with (
            patch.object(intake, "public", return_value=[]),
            patch.object(intake.model13_train, "training", return_value=public_rows),
            patch.object(intake.model13_train, "train", tiny),
        ):
            report = intake.compare([self.train], [self.test], output=output, reviewed=True)
        self.assertEqual(output.stat().st_mode & 0o077, 0)
        self.assertEqual(json.loads((output / "aggregate.json").read_text()), report)
        self.assertNotIn("fixture", json.dumps(report).lower())
        self.assertNotIn("secretword", json.dumps(report).lower())
        _, vocab = intake.model13.load(output / "model13.pt")
        self.assertNotIn("secretword", vocab)
        for k in ("before", "after"):
            self.assertEqual(report[k]["refused"], 1)
