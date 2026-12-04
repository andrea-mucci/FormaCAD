"""Synthetic fixtures exercise validation and private fitting only."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cadbench import human4 as h, human5 as m, human5_intake as private
from tests.test_human4 import fixture


def row(text, split="train"):
    return dict(
        text=text,
        label="fillet",
        authors=["fixture"],
        path="tests/test_cadquery.py",
        lines=[1, 1],
        file_sha256="fixture",
        text_sha256=m.src.digest(text.encode()),
        split=split,
    )


class Human5(unittest.TestCase):
    def test_provenance_and_scores(self):
        data = json.loads(m.OUT.read_text())
        self.assertEqual(data["weights_sha256"], m.src.digest(m.WEIGHTS.read_bytes()))
        rows = data["rows"]
        train = [r for r in rows if r["split"] == "train"]
        self.assertEqual(len(train), 113)
        self.assertTrue(all("text" not in r for r in rows))
        self.assertTrue(all(r["authors"] and ("definition" in r or "call" in r) for r in train))
        self.assertFalse(
            {r["file_sha256"] for r in train}
            & {r["file_sha256"] for r in rows if r["split"] != "train"}
        )
        for split, n in (("test", 28), ("external", 21)):
            cases = [r for r in rows if r["split"] == split]
            self.assertEqual(len(cases), n)
            for version in ("gen4", "gen5"):
                scores = data["summary"][split][version]
                self.assertEqual(
                    scores["offered_correct"],
                    sum(
                        r[version]["offered"] and r[version]["predicted"] == r["label"]
                        for r in cases
                    ),
                )
                self.assertEqual(
                    scores["correct"], sum(r[version]["predicted"] == r["label"] for r in cases)
                )
                self.assertEqual(
                    scores["masked_correct"], sum(r[version]["masked"] == r["label"] for r in cases)
                )

    def test_advice(self):
        model = h.load(m.WEIGHTS)
        self.assertEqual(model.predict("Chamfer the corners")["label"], "chamfer")
        self.assertFalse(model.predict("18 mm")["offer"])
        self.assertEqual(m.NAMES.sub("", "Swept and mirrored"), " and ")

    def test_split_integrity(self):
        a = row("Round the rim")
        m.validate([a])
        for bad in [
            a | dict(authors=[]),
            a | dict(path="examples/Ex002_Block_With_Bored_Center_Hole.py"),
            a | dict(text_sha256="changed"),
            row("ROUND the rim!", "test") | dict(file_sha256="different"),
            row("Another phrase", "external"),
        ]:
            with self.assertRaises(ValueError):
                m.validate([a, bad])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "src/Mod/Part/Gui/Command.cpp"
            f.parent.mkdir(parents=True)
            f.write_text("changed")
            with self.assertRaisesRegex(ValueError, "unmodified"):
                list(m.freecad(Path(d)))

    def test_private_fit(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, out = (Path(d) / x for x in ("a", "b", "private"))
            a.write_text(json.dumps(fixture("Round my top rim")))
            b.write_text(
                json.dumps(fixture("Round my bottom rim") | dict(author="writer02", layout="other"))
            )
            with self.assertRaisesRegex(ValueError, "Review"):
                private.adapt([a], [b], None, out=out)
            with patch.object(m, "records", return_value=[row("ROUND MY TOP RIM!", "external")]):
                with self.assertRaisesRegex(ValueError, "Do not copy"):
                    private.adapt([a], [b], None)
            with patch.object(
                m, "records", return_value=[row("Make fillets"), row("Radius", "test")]
            ):
                private.adapt([a], [b], None)
                self.assertFalse(out.exists())
                report = private.adapt([a], [b], None, out=out, reviewed=True)
                self.assertEqual(report["public_train"], 1)
                self.assertIsNotNone(h.load(out / "intent.pt"))
                self.assertNotIn("writer", (out / "aggregate.json").read_text())
