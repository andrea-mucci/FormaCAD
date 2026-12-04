"""Fixtures exercise validation only. They are synthetic and are never released as human data."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from cadbench import human4 as h, human4_intake as intake, segment3


def fixture(text="Round these edges"):
    return dict(
        schema=intake.SCHEMA,
        author="writer01",
        layout="plate01",
        task="intent",
        label="fillet",
        text=text,
        human_authored=True,
        rights_confirmed=True,
        consent_local_training=True,
    )


class Human(unittest.TestCase):
    def test_source(self):
        data = json.loads((h.OUT / "source.json").read_text())
        self.assertEqual(data["weights_sha256"], hashlib.sha256(h.WEIGHTS.read_bytes()).hexdigest())
        self.assertEqual(
            data["license_sha256"],
            hashlib.sha256((h.OUT / "CadQuery-LICENSE.txt").read_bytes()).hexdigest(),
        )
        rows = data["rows"]
        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "test"]
        self.assertFalse({r["path"] for r in train} & {r["path"] for r in test})
        self.assertEqual(len(rows), len({r["text_sha256"] for r in rows}))
        self.assertTrue(all(r["authors"] and r["call"] and "text" not in r for r in rows))
        self.assertEqual(
            data["summary"]["correct"], sum(r["label"] == r["predicted"] for r in test)
        )
        self.assertEqual(
            data["summary"]["offered_correct"],
            sum(r["offered"] and r["label"] == r["predicted"] for r in test),
        )

    def test_advice(self):
        self.assertEqual(h.suggest("fillet"), h.QUESTIONS["fillet"])
        self.assertEqual(h.suggest("mirror"), h.QUESTIONS["mirror"])
        self.assertIsNone(h.suggest("123 mm"))
        self.assertIsNone(h.suggest(""))

    def test_consent(self):
        self.assertEqual(intake.validate(fixture()), fixture())
        for patch in [
            dict(human_authored=False),
            dict(rights_confirmed=1),
            dict(consent_local_training=False, consent_local_evaluation=True),
            dict(schema="old"),
            dict(label="unknown"),
            dict(author="a@b"),
            dict(text="email me at a@b.org"),
        ]:
            with self.assertRaises(ValueError):
                intake.validate(fixture() | patch)
        with self.assertRaises(ValueError):
            intake.annotated("plate width 10 mm | depth 20 mm")
        with self.assertRaises(ValueError):
            json.loads(
                '{"consent_local_training":false,"consent_local_training":true}',
                object_pairs_hook=intake.unique_object,
            )

    def test_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_text(json.dumps(fixture()))
            for patch in [
                dict(author="different"),
                dict(layout="different"),
                dict(layout="different", author="different", text="round THESE edges!"),
            ]:
                b.write_text(json.dumps(fixture("A second description") | patch))
                with self.assertRaises(ValueError):
                    intake.collect([a], [b])

    def test_local_segmentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for i, p in enumerate((a, b)):
                row = fixture(
                    f"Plate width {90 + i} mm, depth 80 mm, thickness 6 mm, then | through hole X 10 mm, Y 5 mm, diameter 4 mm"
                )
                p.write_text(
                    json.dumps(
                        row
                        | dict(task="segment", label="", author=f"writer{i}", layout=f"family{i}")
                    )
                )
            train, test = intake.collect([a], [b])
            out = Path(tmp) / "private"
            report = intake.train_local(train, test, out)
            self.assertEqual(report["after"]["n"], 1)
            self.assertNotIn("writer", json.dumps(report))
            self.assertNotIn("Plate width", json.dumps(report))
            segment3.load(out / "segment.pt")
            self.assertEqual(
                sorted(p.name for p in out.iterdir()), ["aggregate.json", "segment.pt"]
            )

    @unittest.skipUnless(shutil.which("node"), "Node needed for offline form")
    def test_form(self):
        html = (h.ROOT / "scripts/human4.html").read_text()
        js = html.split("<script>")[1].split("</script>")[0]
        script = (
            """
        const assert=require('node:assert/strict'),elements={};
        const document={getElementById:id=>elements[id]??={value:'',checked:false,checkValidity:()=>true},createElement:()=>({click(){}})};
        let blob;const URL={createObjectURL:b=>{blob=b;return 'local'},revokeObjectURL:()=>{}};
        const setTimeout=()=>{};
        """
            + js
            + """
        el('task').value='intent';el('author').value='writer01';el('layout').value='plate01';
        el('text').value='Round these edges';el('label').value='fillet';
        for(const key of flags)el(key).checked=true;
        refresh(false);assert.equal(el('save').disabled,false);
        el('form').oninput({target:{id:'text'}});assert.equal(el('save').disabled,true);
        for(const key of flags)el(key).checked=true;
        el('form').onsubmit({preventDefault(){}});assert.equal(el('save').disabled,true);
        blob.text().then(x=>console.log(x));
        """
        )
        result = subprocess.run(
            ["node", "-"], input=script, text=True, capture_output=True, check=True
        )
        self.assertEqual(intake.validate(json.loads(result.stdout)), fixture())
