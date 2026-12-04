"""Synthetic private fixtures and public historical adviser checks."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import human9 as history, human9_intake as intake, model9
from tests.test_human8 import fixture, held


def late():
    raw = fixture()
    original = raw["submission"]["text"]
    text = original.replace(" Y 3 mm", "").replace(
        "Keep Y linked", "Give the hole Y 3 mm. Keep the window Y linked"
    )
    raw["submission"]["text"] = text
    for key, record in raw["spans"].items():
        for span in record.values() if isinstance(record, dict) else [record]:
            a, b = span
            if key == "f1_y":
                start = text.index(original[a:b], text.index("Y 3"))
            elif key == "f2_y":
                start = text.index(original[a:b])
            else:
                start = a - (7 if a > original.index(" Y 3 mm") else 0)
            span[:] = [start, start + b - a]
    return raw


class Human9(unittest.TestCase):
    def test_late_owner(self):
        raw = late()
        with self.assertRaises(ValueError):
            intake.previous.validate(raw, "train")
        _, row = intake.validate(raw, "train")
        words, labels = model9.encode_row(row)
        self.assertEqual(labels[words.index("link")][1:], [2, 1, 1])
        owners = [owner for _, owner, *_ in labels if owner >= 0]
        self.assertNotEqual(owners, sorted(owners))

    def test_wrong_reference_and_consent(self):
        for field, value in [
            ("consent_local_use", False),
            ("text", late()["submission"]["text"].replace("feature 1", "feature 2")),
            ("text", late()["submission"]["text"].replace("Y 3 mm", "Y 4 mm")),
        ]:
            raw = late()
            raw["submission"][field] = value
            with self.assertRaises(ValueError):
                intake.validate(raw, "train")
        raw = late()
        raw["spans"]["f2_y"]["link"][1] -= len(" to feature 1")
        with self.assertRaises(ValueError):
            intake.validate(raw, "train")

    def test_split(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(intake, "public_rows", return_value=[]),
            patch.object(intake.model9_train, "public_rows", return_value=[]),
        ):
            a, b = [Path(folder) / k for k in ("train", "test")]
            a.write_text(json.dumps(late()))
            b.write_text(json.dumps(held()))
            train, test = intake.collect([a], [b])
            self.assertEqual(intake.counts(train), dict(rows=1, writers=1, layouts=1))
            self.assertEqual(
                intake.score(test, [intake.reference(test[0]["request"])], None)[0]["refused"], 1
            )
            b.write_text(json.dumps(held() | dict(author="Writer_A")))
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                intake.collect([a], [b])

    def test_edit_and_missing_link(self):
        row = intake.validate(late(), "train")[1]
        refs = intake.reference(row["request"])
        with patch.object(model9, "predict", return_value=row):
            totals, matches = intake.score([row], [refs], None)
            self.assertEqual(matches, [True])
            self.assertEqual(totals["matched_links"], 1)
            with patch.object(
                intake, "compare_shapes", side_effect=[dict(ok=True), dict(ok=False)]
            ):
                self.assertEqual(intake.evaluate(row, refs, None), ("geometry_failed", 1))
        independent = deepcopy(row)
        req = independent["request"]
        del req["relations"]
        req["parameters"]["f2_y"] = 3
        with patch.object(model9, "predict", return_value=independent):
            self.assertEqual(intake.evaluate(row, refs, None), ("wrong", 0))

    def test_local_fit(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        train = [intake.validate(late(), "train")[1]]
        test = [intake.validate(held(), "test")[1]]
        fit = intake.model9_train.train

        def tiny(path, extra):
            self.assertEqual(set(extra[0]), {"text", "request", "spans"})
            fit(path, extra=extra, epochs=1)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(intake.model9_train, "public_rows", return_value=[]),
            patch.object(intake.model9_train, "train", tiny),
        ):
            path = Path(tmp) / "private"
            report = intake.fit(train, test, path)
            self.assertEqual(report["after"]["refused"], 1)
            self.assertNotIn(
                "secretword",
                torch.load(path / "model9.pt", map_location="cpu", weights_only=True)["vocab"],
            )
            text = (path / "aggregate.json").read_text()
            self.assertNotIn(train[0]["text"], text)
            self.assertNotIn(train[0]["writer"], text)

    def test_mask_train_only(self):
        row = dict(split="train", label="hole", text="Drill a hole through the plate")
        pairs = history.examples([row], True)
        self.assertEqual(len(pairs), 2)
        self.assertNotIn("hole", pairs[-1]["text"])
        with self.assertRaises(ValueError):
            history.examples([row | dict(split="new_occt")], False)

    def test_provenance(self):
        report = json.loads(history.OUT.read_text())
        self.assertEqual(report["weights_sha256"], history.src.digest(history.WEIGHTS.read_bytes()))
        self.assertEqual(
            report["previous_manifest_sha256"], history.src.digest(history.human7.OUT.read_bytes())
        )
        self.assertEqual(report["released"], "expanded")
        self.assertEqual(report["train"], 233)
        self.assertEqual(len(report["decisions"]), 98)
        split = {}
        for row in report["sources"]:
            self.assertNotIn("text", row)
            self.assertEqual(split.setdefault(row["file_sha256"], row["split"]), row["split"])
        self.assertEqual(history.h.load(history.WEIGHTS).predict("drill a hole")["label"], "hole")
