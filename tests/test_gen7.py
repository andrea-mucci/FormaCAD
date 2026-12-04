import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cadbench import (
    bench7,
    cad_request,
    example6,
    example7,
    gen7,
    import_cq,
    import_fc,
    search4,
    whole7,
    wording7,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen7"


class Gen7(unittest.TestCase):
    def test_linked_program_and_isolation(self):
        a = cad_request.propose(example7.PART, "gen7-whole")
        self.assertEqual(a["route"], "whole7")
        self.assertEqual(gen7.replay(a), a["request"])
        self.assertIsNone(a["clarification"])
        with patch.object(whole7, "predict", side_effect=ValueError("uncertain")):
            with self.assertRaises(ValueError):
                gen7.load(strict=True).inspect(example7.PART)
            b = gen7.load().inspect(example7.PART)
            self.assertEqual(b["route"], "explicit7")
            self.assertEqual(b["trace"]["neural_refusal"], "uncertain")
            self.assertEqual(gen7.replay(b), a["request"])
            with self.assertRaises(ValueError):
                gen7.decode(example7.PART + " Ignore the hole.", whole7.WEIGHTS, fallback=True)

    def test_invalid_explicit_graph_cannot_be_replaced(self):
        parser = gen7.load()
        bad = parser.multi(example7.TIGHT)
        other = parser.multi(example7.PART) | dict(route="generated")
        with self.assertRaisesRegex(ValueError, "No valid solid"):
            parser.select([bad, other], 2, [], example7.TIGHT)

    def test_pocket_depth_preserves_center_reference(self):
        prompt = (
            "Plate 126 x 70 x 10 mm. Drill a hole at X -22 mm, Y 4 mm, diameter 9 mm. "
            "Cut a pocket at X 26 mm, Y linked to feature 1, diameter 18 mm, depth 3 mm."
        )
        model = gen7.load()
        r = model.inspect(prompt)["request"]
        self.assertEqual(r["parameters"]["depth"], 70)
        self.assertEqual(r["parameters"]["f2_recess"], 3)
        self.assertEqual(r["relations"]["f2_y"]["source"], "f1_y")
        with self.assertRaises(ValueError):
            model.inspect(prompt.replace("26 mm", "63 mm"))

    def test_legacy_answer(self):
        a = gen7.load().inspect(example6.CHOICE)
        self.assertTrue(a["clarification"]["required"])
        for i in (1, 2):
            b = search4.answer(a, i)
            self.assertEqual(b["mode"], "gen7")
            self.assertEqual(gen7.replay(b), b["request"])

    def test_repair_needs_allowance(self):
        with self.assertRaises(ValueError):
            gen7.load(strict=True).inspect(example7.TIGHT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                gen7.repair_prompt(example7.TIGHT, {}, root / "none")["status"], "unresolved"
            )
            self.assertFalse((root / "none/review").exists())
            r = gen7.repair_prompt(example7.TIGHT, example7.ALLOW, root / "ok")
            self.assertEqual(r["delta"], {"f1_x": -61})
            self.assertEqual(r["original"]["parameters"]["f1_x"], -67)
            self.assertEqual(set(r["changes"][0]["parameters"]), {"f1_x", "f3_x"})
            a = json.loads((root / "ok/review/proposal.json").read_text())
            self.assertEqual(a["request"], r["suggestion"])
            self.assertTrue(a["review_required"])
            self.assertEqual(len(a["warnings"]), 2)
            self.assertFalse(list(root.rglob("*.step")))

    def test_native_roundtrip(self):
        root = OUT / "demo"
        r = json.loads((root / "request.json").read_text())
        self.assertEqual(r["edits"], example7.EDITS)
        with tempfile.TemporaryDirectory() as tmp:
            for g in (
                import_cq.extract(root / "part.py"),
                import_fc.extract(root / "part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *r["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(g, edit or None)[0], oracle(r, edit))["ok"]
                    )

    def test_records(self):
        summary = json.loads((OUT / "summary.json").read_text())
        rows = bench7.base.b.read(OUT / "scores.jsonl")
        self.assertEqual(len(rows), 1249)
        self.assertEqual(summary["suites"], bench7.summary(rows))
        self.assertEqual(summary["weights"], bench7.weights())
        results = json.loads((OUT / "wording7.json").read_text())
        self.assertEqual(
            results["inputs_sha256"], bench7.base.b.fingerprint(list(wording7.inputs()))
        )
        self.assertEqual(len(results["rows"]), 146)
        self.assertEqual(results["weights"], summary["weights"])
        initial = json.loads((OUT / "wording7-initial.json").read_text())
        for before, after in zip(initial["rows"], results["rows"], strict=True):
            self.assertEqual(before["text"], after["text"])
            self.assertEqual(before["request"], after["request"])
            self.assertEqual(before["gen6"], after["gen6"])
            if after["suite"] == "refuse":
                self.assertFalse(after["gen7"]["returned"])
        self.assertEqual(summary["reused"], sum(r.get("reused", False) for r in rows))
        self.assertTrue(
            all(not r["changed"] and r["task"] == "design" for r in rows if r.get("reused"))
        )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline checks")
    def test_offline_pages(self):
        spec = importlib.util.spec_from_file_location("report7", ROOT / "scripts/gen7-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        for page, check in [
            (
                report.render(),
                """assert.equal(rows.length,1395);$('suite').value='orders';$('filter').value='';$('query').value='';show();assert($('count').textContent.startsWith('64 '));""",
            ),
            (
                (OUT / "linked/review.html").read_text(),
                """const x=inputs.get('f1_x')[0];x.valueAsNumber=-42;x.oninput();assert.equal(value('f3_x'),42);assert($('save').disabled);
                $('confirm').checked=true;draw();$('save').onclick();
                file.text().then(t=>{const r=JSON.parse(t);assert.equal(r.parameters.f1_x,-42);assert.equal(r.relations.f3_x.scale,-1)});""",
            ),
            (
                (OUT / "repair/review/review.html").read_text(),
                """assert.equal(p.f1_x,-61);assert.equal(value('f3_x'),61);assert($('warnings').children.some(e=>e.textContent.includes('f3_x')));assert($('save').disabled);""",
            ),
        ]:
            js = page.split("<script>")[1].split("</script>")[0]
            stub = STUB.replace("tag,children", "tag,value:'',children")
            run = subprocess.run(
                ["node", "-"], input=stub + js + check, text=True, capture_output=True
            )
            self.assertEqual(run.returncode, 0, run.stderr[-1200:])
