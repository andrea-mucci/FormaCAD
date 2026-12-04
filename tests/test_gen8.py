import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cadbench import (
    bench8,
    cad_request,
    check8,
    corpus8,
    example6,
    example7,
    example8,
    gen8,
    import_cq,
    import_fc,
    model8,
    model8_train,
    overlap8,
    search4,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen8"


class Gen8(unittest.TestCase):
    def test_review_and_replay(self):
        for mode in ("gen8", "gen8-whole"):
            a = cad_request.propose(example8.PART, mode)
            self.assertEqual(a["route"], "model8")
            self.assertEqual(a["mode"], mode)
            self.assertTrue(a["review_required"])
            self.assertEqual(gen8.replay(a), a["request"])
            self.assertEqual(a["request"]["relations"]["f2_y"]["source"], "f1_y")
            trace = a["trace"]
            span = trace["evidence"]["f1_x"]["value"]
            self.assertEqual(trace["interpreted_text"][slice(*span)], "-32")
            with tempfile.TemporaryDirectory() as tmp:
                page = cad_request.review(a, Path(tmp) / "review")
                self.assertIn("Check how the model read", page.read_text())

    def test_isolation_and_explicit_priority(self):
        with patch.object(model8, "predict", side_effect=ValueError("abstain")) as predict:
            self.assertEqual(gen8.load().inspect(example7.PART)["route"], "whole7")
            predict.assert_not_called()
            with self.assertRaises(ValueError):
                gen8.load(strict=True).inspect(example7.PART)
            self.assertTrue(predict.called)
        with self.assertRaises(ValueError):
            gen8.load().inspect(example7.TIGHT)

    def test_legacy_choice(self):
        a = gen8.load().inspect(example6.CHOICE)
        self.assertTrue(a["clarification"])
        for i in (1, 2):
            choice = search4.answer(a, i)
            self.assertEqual(choice["mode"], "gen8")
            self.assertEqual(gen8.replay(choice), choice["request"])

    def test_native_roundtrip(self):
        root = OUT / "demo"
        r = json.loads((root / "request.json").read_text())
        self.assertEqual(r["edits"], example8.EDITS)
        with tempfile.TemporaryDirectory() as tmp:
            for graph in (
                import_cq.extract(root / "part.py"),
                import_fc.extract(root / "part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *r["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(r, edit))["ok"]
                    )

    def test_development_controls(self):
        current = check8.run()
        self.assertEqual(current, json.loads((OUT / "check.json").read_text()))
        self.assertEqual(current["passed"], current["n"])
        initial = json.loads((OUT / "check-initial.json").read_text())
        for before, after in zip(initial["rows"], current["rows"], strict=True):
            self.assertEqual(before["text"], after["text"])
            self.assertEqual(before["request"], after["request"])

    def test_training_audit(self):
        row = next(model8_train.public_rows())
        self.assertIsNone(corpus8.check(row))
        self.assertEqual(corpus8.check(row | dict(spans={}))["stage"], "annotation")
        with patch.object(search4, "solid", side_effect=ValueError("invalid")):
            self.assertEqual(corpus8.check(row)["stage"], "nominal solid")

    def test_published_results(self):
        scores = OUT / "scores.jsonl"
        report = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(
            report.pop("scores_sha256"), hashlib.sha256(scores.read_bytes()).hexdigest()
        )
        self.assertEqual(report, bench8.summary(bench8.base.b.read(scores)))
        self.assertEqual(report["n"], 1249)
        self.assertEqual(report["reused"], 0)
        overlap = overlap8.audit()
        self.assertEqual(overlap, json.loads((OUT / "overlap.json").read_text()))
        corpus = json.loads((OUT / "corpus.json").read_text())
        self.assertEqual(corpus["training_sha256"], overlap["training_sha256"])
        self.assertEqual(corpus["n"], overlap["training"])
        self.assertEqual(corpus["passed"] + len(corpus["failures"]), corpus["n"])
        for suite in overlap["evaluation_matches"].values():
            self.assertEqual(suite["text"], 0)

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_offline(self):
        spec = importlib.util.spec_from_file_location("report8", ROOT / "scripts/gen8-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        for page, check in [
            (
                report.render(),
                """assert.equal(rows.length,1435);$('suite').value='fresh_prose';show();assert($('count').textContent.startsWith('8 '));""",
            ),
            (
                (OUT / "linked/review.html").read_text(),
                """assert.equal($('evidence').hidden,false);
            const btn=$('anchors').children.map(r=>r.children[0]).find(b=>b.textContent.startsWith('f1_x '));
            btn.onclick();assert($('reading').children.some(e=>e.tag==='mark'&&e.textContent==='-32'));
            const y=inputs.get('f1_y')[0];y.valueAsNumber=-11;y.oninput();assert.equal(value('f2_y'),-11);
            assert($('save').disabled);$('confirm').checked=true;draw();$('save').onclick();
            file.text().then(t=>assert.equal(JSON.parse(t).parameters.f1_y,-11));""",
            ),
        ]:
            js = page.split("<script>")[1].split("</script>")[0]
            run = subprocess.run(
                ["node", "-"],
                input=STUB.replace("tag,children", "tag,value:'',children") + js + check,
                text=True,
                capture_output=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr[-1000:])
