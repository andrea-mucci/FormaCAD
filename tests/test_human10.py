"""Historical dimension audits and private Gen-10 intake on synthetic fixtures."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import torch

from cadbench import human10 as h, human10_intake as intake
from tests.test_human9 import late
from tests.test_human8 import held


class Historical(unittest.TestCase):
    def test_scanner(self):
        text = "X -3.1 cm, Y .5 inches and 8 in diameter. Keep 0."
        rows = list(h.mentions(text))
        self.assertEqual([m["mm"] for m in rows], [-31, 12.7, None, 0])
        for m in rows:
            self.assertEqual(text[m["start"] : m["end"]], m["number"])
        a, b = ["Width 29 mm", "Width 5 mm"]
        self.assertTrue(
            torch.equal(h.features(a, next(h.mentions(a))), h.features(b, next(h.mentions(b))))
        )
        self.assertEqual(h.inspect("No numbers here"), [])
        self.assertEqual(h.inspect("Height 2.5 cm")[0]["mm"], 25)

    def test_pin(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "files/lego.FCStd"
            path.parent.mkdir()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed upstream"):
                h.read(h.MANUAL, "files/lego.FCStd", Path(folder))

    def test_addresses(self):
        root = ET.fromstring("""<Document><ObjectData><Object name="Sketch"><Properties>
        <Property name="Placement"><Placement Px="-4"/></Property>
        <Property name="Constraints"><Constrain Value="-8"/></Property>
        </Properties></Object></ObjectData></Document>""")
        self.assertEqual(h.native_value(root, "Sketch.Px"), -4)
        self.assertEqual(h.native_value(root, "Sketch.C0"), -8)
        self.assertEqual(h.native_value(root, "Sketch.M0"), 8)

    def test_published(self):
        report = json.loads(h.OUT.read_text())
        self.assertEqual(sha256(h.WEIGHTS.read_bytes()).hexdigest(), report["weights_sha256"])
        self.assertEqual(json.loads(h.PINS.read_text()), report["sources"]["files"])
        paths = {}
        seen = set()
        linked = 0
        for row in report["rows"]:
            self.assertNotIn("text", row)
            self.assertNotIn(row["text_sha256"], seen)
            seen.add(row["text_sha256"])
            self.assertEqual(paths.setdefault(row["path"], row["split"]), row["split"])
            for m in row["mentions"]:
                self.assertEqual("predicted" in m, row["split"] != "train")
                if "native" in m:
                    self.assertAlmostEqual(m["native"]["value_mm"], m["mm"])
                    linked += 1
        self.assertEqual(linked, 54)
        for group, result in report["evaluation"].items():
            rows = [r for r in report["rows"] if r["split"] == group]
            items = [m for r in rows for m in r["mentions"]]
            for k, expected in result["scores"].items():
                actual = h.metrics([m["label"] for m in items], [m["predicted"][k] for m in items])
                actual["exact_passages"] = sum(
                    all(m["predicted"][k] == m["label"] for m in r["mentions"]) for r in rows
                )
                self.assertEqual(actual, expected)

    def test_training(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rows = list(h.synthetic())
        a, b = h.fit(rows, 31), h.fit(rows, 31)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        self.assertEqual(h.evaluate(rows, {"test": [a]})["scores"]["test"]["missed"], 0)


class Private(unittest.TestCase):
    def test_split(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(intake.old, "public_rows", return_value=[]),
            patch.object(intake.old.model9_train, "public_rows", return_value=[]),
        ):
            train, test = [Path(folder) / k for k in ("train", "test")]
            train.write_text(json.dumps(late()))
            test.write_text(json.dumps(held()))
            a, b = intake.collect([train], [test])
            self.assertEqual(len(a), len(b))
            with patch.object(intake, "inference_words", return_value=intake.old.words(a[0])):
                with self.assertRaisesRegex(ValueError, "inference repeats"):
                    intake.collect([train], [test])
            test.write_text(json.dumps(held() | dict(author="Writer_A")))
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                intake.collect([train], [test])

    def test_local_refit(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        train = [intake.old.validate(late(), "train")[1]]
        test = [intake.old.validate(held(), "test")[1]]
        real = intake.model10_train.train

        def tiny(path, extra):
            self.assertEqual(set(extra[0]), {"request", "text", "spans"})
            real(path, extra=extra, epochs=1)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(intake.old.model9_train, "public_rows", return_value=[]),
            patch.object(intake.model10_train, "train", tiny),
        ):
            path = Path(folder) / "private"
            result = intake.fit(train, test, path)
            self.assertNotIn(train[0]["writer"], json.dumps(result))
            _, vocab = intake.model10.load(path / "model10.pt")
            self.assertNotIn("secretword", vocab)
