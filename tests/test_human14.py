"""All submissions here are generated fixtures. No participants or published private fits."""

from itertools import islice
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from cadbench import human14_cards as cards, human14_intake as intake, model14, model14_train


def fixture(layout, author):
    c = next(c for c in cards.cards() if c["layout"] == layout)
    row = dict(
        schema=cards.SCHEMA,
        layout=layout,
        author=author,
        split=c["split"],
        design_sha256=cards.identity(c),
    ) | dict.fromkeys(cards.FLAGS, True)
    q = c["request"]
    labels = {}
    for mode in cards.MODES:
        if c["split"] == "test":
            row[mode] = "Secretword fixture beyond the grammar " + mode
            continue
        stock = ["width", "depth", "thickness"]
        if mode == "reordered":
            stock.reverse()
        sections = [
            "[[plate:Plate]] " + ", ".join(f"{k} [[{k}:{q['parameters'][k]}]] mm" for k in stock)
        ]
        for i, f in enumerate(q["features"], 1):
            name = "window" if f["kind"] == "rectangle" else f["kind"]
            clause = [f"[[f{i}:{name}]]"]
            fields = list(model14.m.w.FIELDS[f["kind"]])
            for field in fields[::-1] if mode == "reordered" else fields:
                key = f[field]
                label = "depth" if field == "recess" else field
                if key in q["parameters"]:
                    value = q["parameters"][key]
                    clause.append(f"{label} [[{key}:{value}]] mm")
                else:
                    link = q["relations"][key]
                    verb = "same as" if link["scale"] == 1 else "opposite of"
                    clause.append(f"{label} [[{key}:{verb} feature {link['source'][1]}]]")
            sections.append(", ".join(clause))
        marked = ". ".join(sections) + "."
        row[mode] = re.sub(r"\[\[\w+:(.+?)\]\]", r"\1", marked)
        labels[mode] = dict(marked=marked, exclude=None)
    row["response_sha256"] = intake.checksum(row)
    return dict(submission=row, labels=labels, reviewed=True) if labels else row


class Collection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "annotations"
        self.test = self.root / "responses"
        self.train.write_text(json.dumps(fixture("train-4", "FixtureA")))
        self.test.write_text(json.dumps(fixture("test-4", "FixtureB")))

    def test_audited_pages(self):
        import hashlib

        audit = json.loads((cards.ROOT / "results/gen14/human_cards.json").read_text())
        self.assertEqual(audit["synthetic_rows"], 4096)
        for card, row in zip(cards.cards(), audit["rows"], strict=True):
            self.assertTrue(row["original_and_edited_verified"])
            self.assertEqual(row["design_sha256"], cards.identity(card))
            self.assertEqual(
                row["html_sha256"], hashlib.sha256(cards.render(card).encode()).hexdigest()
            )

    def test_card_archive(self):
        path = self.root / "cards.zip"
        cards.kit(path)
        with ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(len(z.namelist()), 11)
            for name, data in cards.files():
                self.assertEqual(z.read(name), data)

    @unittest.skipUnless(shutil.which("node"), "Offline interaction requires Node")
    def test_offline(self):
        page = cards.render(next(cards.cards()))
        self.assertIn("default-src 'none'", page)
        script = page.split("<script>")[1].split("</script>")[0]
        stub = """
        const assert=require('node:assert/strict');
        const elements={};
        const document={getElementById:id=>elements[id]??={value:'',checked:false,focus(){}},createElement:()=>({click(){}})};
        let file;
        const URL={createObjectURL(blob){file=blob;return 'offline'},revokeObjectURL(){}};
        const setTimeout=fn=>fn();
        """
        test = """
        (async()=>{
          el('author').value='FixtureA';el('natural').value='A plate of width 12 mm ©';
          el('lock').onclick();assert(el('natural').readOnly);
          el('reordered').value='The plate is 12 mm wide.';
          refresh(false);assert(el('save').disabled);
          for(const id of flags)el(id).checked=true;
          refresh(false);assert(!el('save').disabled);
          el('form').oninput({target:el('reordered')});assert(el('save').disabled);
          for(const id of flags)el(id).checked=true;
          await el('form').onsubmit({preventDefault(){}});
          assert(el('save').disabled);console.log(await file.text());
        })();
        """
        row = json.loads(
            subprocess.check_output(["node", "-"], input=stub + script + test, text=True)
        )
        self.assertEqual(len(intake.submission(row, "train")), 2)

    def test_identity_consent_and_annotations(self):
        record = intake.read(self.train)
        raw = record["submission"]
        for patch_data in [
            dict(split="test"),
            dict(design_sha256="0"),
            dict(natural="tampered request"),
            dict(consent_local_use=1),
            dict(human_authored=False),
        ]:
            with self.assertRaises(ValueError):
                intake.submission(raw | patch_data, "train")
        with self.assertRaises(ValueError):
            intake.sheet(self.test, self.root / "bad")
        source = self.root / "raw"
        source.write_text(json.dumps(raw))
        intake.sheet(source, self.root / "sheet")
        self.assertFalse(intake.read(self.root / "sheet")["reviewed"])
        record["labels"]["natural"]["marked"] += "!"
        self.train.write_text(json.dumps(record))
        with (
            patch.object(intake, "corpora", return_value=([], [])),
            self.assertRaisesRegex(ValueError, "Preserve"),
        ):
            intake.collect([self.train], [self.test])

    def test_overlap_and_exclusions(self):
        row = intake.read(self.test)
        changed = row | dict(author="fixturea")
        changed["response_sha256"] = intake.checksum(changed)
        self.test.write_text(json.dumps(changed))
        with (
            patch.object(intake, "corpora", return_value=([], [])),
            self.assertRaisesRegex(ValueError, "crosses"),
        ):
            intake.collect([self.train], [self.test])
        record = intake.read(self.train)
        row["natural"] = "Please " + record["submission"]["natural"]
        row["response_sha256"] = intake.checksum(row)
        self.test.write_text(json.dumps(row))
        with (
            patch.object(intake, "corpora", return_value=([], [])),
            self.assertRaisesRegex(ValueError, "tokenization"),
        ):
            intake.collect([self.train], [self.test])
        self.test.write_text(json.dumps(fixture("test-4", "FixtureB")))
        record["labels"]["reordered"] = dict(
            marked=record["submission"]["reordered"], exclude="unsupported"
        )
        self.train.write_text(json.dumps(record))
        with patch.object(intake, "corpora", return_value=([], [])):
            fitted, held, excluded = intake.collect([self.train], [self.test])
            self.assertEqual((len(fitted), len(held), excluded), (1, 2, {"unsupported": 1}))

    def test_private_fit(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(model14.m.load.cache_clear)
        public = list(islice(model14_train.training(), 3))
        train = model14_train.train

        def tiny(path, extra):
            self.assertEqual(len(extra), 2)
            self.assertTrue(all(set(r) == {"text", "request", "spans"} for r in extra))
            train(path, extra=extra, epochs=1)

        out = self.root / "private"
        with (
            patch.object(intake, "corpora", return_value=([], public)),
            patch.object(model14_train, "training", return_value=public),
            patch.object(model14_train, "train", tiny),
        ):
            with self.assertRaisesRegex(ValueError, "Review consent"):
                intake.compare([self.train], [self.test], output=out)
            baseline = intake.compare([], [self.test], evaluation_only=True)
            report = intake.compare([self.train], [self.test], output=out, reviewed=True)
        self.assertEqual(report["annotated_order_changes"]["changed_both"], 1)
        self.assertEqual(report["before"], baseline["baseline"])
        self.assertEqual(report["after"]["pairs"]["neither"], 1)
        self.assertEqual(out.stat().st_mode & 0o077, 0)
        self.assertEqual(intake.read(out / "aggregate.json"), report)
        self.assertNotIn("fixture", json.dumps(report).lower())
        self.assertNotIn("secretword", model14.load(out / model14.WEIGHTS.name)[1])
