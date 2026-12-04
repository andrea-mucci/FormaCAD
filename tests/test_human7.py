"""All private contributions here are synthetic test fixtures, never public training data."""

import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import human7 as public, human7_intake as intake, whole7_data as data


def fixture(split, seed=808):
    order = next(o for o in data.ORDERS if (o in data.HELD) == (split == "test"))
    return dict(
        schema=intake.SCHEMA,
        author="writer_" + split,
        layout="family_" + split,
        split=split,
        **dict.fromkeys(intake.FLAGS, True),
        **data.sample(Random(seed), order),
    )


class Historical(unittest.TestCase):
    def test_attribution_and_scores(self):
        report = json.loads(public.OUT.read_text())
        self.assertEqual(
            public.source.digest(public.WEIGHTS.read_bytes()), report["weights_sha256"]
        )
        self.assertEqual(
            public.source.digest(public.human5.OUT.read_bytes()), report["historical_sha256"]
        )
        pins = json.loads(public.PINS.read_text())
        seen = set()
        for row in report["rows"]:
            self.assertNotIn("text", row)
            if row["split"] in ("train", "occt_test"):
                pin = pins[row["path"]]
                self.assertEqual(pin["sha256"], row["file_sha256"])
                self.assertEqual(pin["split"], row["split"])
                self.assertIn(row["lines"], pin["labels"][row["label"]])
                self.assertTrue(row["file_notice"])
            self.assertNotIn(row["text_sha256"], seen)
            seen.add(row["text_sha256"])
        self.assertEqual(report["summary"]["train"], 196)
        for split, n in (("test", 28), ("external", 21), ("occt_test", 23)):
            rows = [r for r in report["rows"] if r["split"] == split]
            self.assertEqual(len(rows), n)
            for model in ("gen5", "gen7"):
                scores = report["summary"][split][model]
                self.assertEqual(
                    scores["correct"], sum(r[model]["predicted"] == r["label"] for r in rows)
                )
                self.assertEqual(
                    scores["offered_correct"],
                    sum(r[model]["offered"] and r[model]["predicted"] == r["label"] for r in rows),
                )
        self.assertFalse(public.h.load(public.WEIGHTS).predict("15 mm")["offer"])

    def test_extraction_guards(self):
        self.assertEqual(public.extract(["  //! Cut  a", "//! feature."], 1, 2), "Cut a feature.")
        with self.assertRaises(ValueError):
            public.extract(["//! prose", "void code();"], 1, 2)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "file").write_text("modified")
            with self.assertRaises(ValueError):
                public.read("file", Path(d), "wrong")
        r = dict(text="A hole", label="hole", split="train", path="one", file_sha256="one")
        t = r | dict(text="Other", split="occt_test", path="two", file_sha256="two")
        public.validate([], [r, t])
        for change in [dict(path="one"), dict(text="A HOLE!"), dict(file_sha256="one")]:
            with self.assertRaises(ValueError):
                public.validate([], [r, t | change])


class Private(unittest.TestCase):
    def test_permissions_alignment_and_geometry(self):
        row = fixture("train")
        intake.validate(row, "train")
        for change in [
            dict(split="test"),
            dict(consent_local_use=1),
            dict(human_authored=False),
            dict(rights_confirmed=False),
            dict(text="different words"),
            dict(extra=1),
        ]:
            with self.assertRaises(ValueError):
                intake.validate(row | change, "train")
        test = fixture("test") | dict(text="Unrecognized language remains in the denominator")
        intake.validate(test, "test")
        self.assertEqual(intake.score([test], intake.w.SMALL)["refused"], 1)
        test["request"]["parameters"]["width"] = 1
        with self.assertRaises(ValueError):
            intake.validate(test, "test")

    def test_disjoint_contributions(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = (Path(d) / x for x in ("train", "test"))
            train, test = fixture("train"), fixture("test")
            a.write_text(json.dumps(train))
            b.write_text(json.dumps(test))
            groups = intake.collect([a], [b])
            self.assertEqual([len(g) for g in groups], [1, 1])
            self.assertEqual(set(groups[0][0]), {"text", "request"})
            with patch.object(intake, "public_rows", return_value=[]):
                for change in [
                    dict(author=train["author"].upper()),
                    dict(layout=train["layout"]),
                    dict(request=train["request"]),
                    dict(text=train["text"].upper()),
                ]:
                    b.write_text(json.dumps(test | change))
                    with self.assertRaises(ValueError):
                        intake.collect([a], [b])
            b.write_text(json.dumps(test))
            a.write_text(json.dumps(train | next(data.training())))
            with self.assertRaisesRegex(ValueError, "public wording"):
                intake.collect([a], [b])

    def test_private_training_smoke(self):
        # Exercise the actual optimizer on a tiny fixture without writing any public weights.
        train, test = fixture("train"), fixture("test")
        real_train = intake.whole7_train.train

        def tiny(path, *, extra):
            self.assertEqual(extra, [train])
            real_train(path, extra=extra, small=True, epochs=1)

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(data, "training", return_value=[train]),
            patch.object(intake.whole7_train, "train", tiny),
            patch.object(intake.w, "WEIGHTS", intake.w.SMALL),
        ):
            out = Path(d) / "private"
            result = intake.fit([train], [test], out)
            self.assertEqual(result["after"]["total"], 1)
            self.assertEqual(torch.load(out / "whole7.pt", weights_only=True)["extra"], 1)
            self.assertNotIn(test["text"], (out / "aggregate.json").read_text())
            with self.assertRaises(FileExistsError):
                intake.fit([train], [test], out)
