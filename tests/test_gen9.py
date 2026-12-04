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
    bench9,
    cad_request,
    check8,
    example6,
    example7,
    example9,
    gen9,
    import_cq,
    import_fc,
    model9,
    search4,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen9"


class Integration(unittest.TestCase):
    def test_delayed_fields_and_replay(self):
        for mode in ("gen9", "gen9-whole"):
            a = cad_request.propose(example9.PART, mode)
            self.assertEqual(a["route"], "model9")
            self.assertEqual(a["mode"], mode)
            self.assertTrue(a["review_required"])
            self.assertIsNone(a["clarification"])
            self.assertEqual(gen9.replay(a), example9.target())
            self.assertEqual(a["request"], example9.target())
            for key, link in a["request"]["relations"].items():
                pointer = a["trace"]["pointers"][key]
                self.assertEqual(pointer["owner"], int(key[1]))
                self.assertEqual(pointer["source"], int(link["source"][1]))
                self.assertAlmostEqual(sum(pointer["sources"]), 1, places=4)

    def test_standalone_and_previous_modes(self):
        with patch.object(model9, "predict", side_effect=ValueError("uncertain")):
            with self.assertRaises(ValueError):
                gen9.load(strict=True).inspect(example7.PART)
            self.assertEqual(gen9.load().inspect(example7.PART)["route"], "whole7")
        a = gen9.load().inspect(example6.CHOICE)
        self.assertTrue(a["clarification"])
        for i in (1, 2):
            b = search4.answer(a, i)
            self.assertEqual(b["mode"], "gen9")
            self.assertEqual(gen9.replay(b), b["request"])

    def test_matching_solid_different_links_need_choice(self):
        from copy import deepcopy

        parser = gen9.load()
        linked = parser.cross_feature(example9.PART)
        fixed = deepcopy(linked)
        fixed.update(route="model8", source="independent comparison")
        req = fixed["request"]
        del req["relations"]["f2_y"]
        req["parameters"]["f2_y"] = req["parameters"]["f1_y"]
        self.assertTrue(compare_shapes(oracle(req, {}), oracle(linked["request"], {}))["ok"])
        result = parser.select([linked, fixed], 2, [], example9.PART)
        self.assertEqual(len(result["clarification"]["options"]), 2)

    def test_native_roundtrip(self):
        root = OUT / "demo"
        r = json.loads((root / "request.json").read_text())
        self.assertEqual(r, example9.target() | dict(edits=example9.EDITS))
        with tempfile.TemporaryDirectory() as tmp:
            for graph in (
                import_cq.extract(root / "part.py"),
                import_fc.extract(root / "part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *r["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(r, edit))["ok"]
                    )

    def test_records(self):
        scores = OUT / "scores.jsonl"
        report = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(
            report.pop("scores_sha256"), hashlib.sha256(scores.read_bytes()).hexdigest()
        )
        self.assertEqual(report, bench9.summary(bench9.base.b.read(scores)))
        self.assertEqual(report["n"], 1249)
        self.assertEqual(report["reused"], 0)
        self.assertEqual(check8.run(gen9.load()), json.loads((OUT / "check.json").read_text()))

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_offline(self):
        spec = importlib.util.spec_from_file_location("report9", ROOT / "scripts/gen9-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        for page, check in [
            (
                report.render(),
                """assert.equal(rows.length,1489);$('suite').value='new_deferred';show();assert($('count').textContent.startsWith('10 '));assert($('transfer').children.length===7);
            const first=$('list').children[0];first.open=true;first.ontoggle();assert.equal(first.children[1].tag,'table');""",
            ),
            (
                (OUT / "linked/review.html").read_text(),
                """assert.equal($('evidence').hidden,false);
            const btn=$('anchors').children.map(r=>r.children[0]).find(b=>b.textContent.startsWith('f2_y '));
            btn.onclick();assert(!$('assignment').hidden);assert.deepEqual($('reading').children.filter(e=>e.tag==='mark').map(e=>e.title).sort(),['Field','Owner','Source']);
            const t=$('assignment').children.find(e=>e.tag==='table');assert.equal(t.children.length,5);
            assert(t.children[3].children[1].textContent.includes('✓'));assert(t.children[2].children[2].textContent.includes('✓'));
            const y=inputs.get('f1_y')[0];y.valueAsNumber=-12;y.oninput();assert.equal(value('f2_y'),-12);assert.equal(value('f3_y'),12);
            assert($('save').disabled);$('confirm').checked=true;draw();$('save').onclick();
            file.text().then(t=>assert.equal(JSON.parse(t).parameters.f1_y,-12));""",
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
