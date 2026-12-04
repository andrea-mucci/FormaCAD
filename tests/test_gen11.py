import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from cadbench import (
    bench11,
    cad_request,
    dialog11,
    example11,
    gen11,
    import_cq,
    import_fc,
    long11_cases,
    model11_data,
    prose11,
    wording11,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen11"


class Integration(unittest.TestCase):
    def test_ordered_lists(self):
        q = model11_data.target()
        gen11.check_order("Use mm diameters are 10, 16 and 10 respectively", q)
        for text in [
            "Diameters are 10, 10 and 16 mm respectively",
            "Lengths are 10 and 20 mm respectively",
            "Use 2 cm and 7 mm respectively",
            "Use the two listed values respectively",
        ]:
            with self.assertRaisesRegex(ValueError, "ordered dimensions"):
                gen11.check_order(text, q)

    def test_truncated_long_input(self):
        with self.assertRaises(ValueError):
            gen11.model11.predict("Plate mm hole hole hole hole")

    def test_long_replay(self):
        a = cad_request.propose(example11.PART, "gen11")
        self.assertEqual(a["route"], "model11")
        self.assertEqual(gen11.replay(a), model11_data.target())
        self.assertFalse(a["clarification"])
        self.assertTrue(a["review_required"])
        self.assertEqual(a, json.loads((OUT / "demo/proposal.json").read_text()))
        for c in a["candidates"]:
            self.assertEqual(c["mode"], "gen11")

    def test_native_edits(self):
        native = OUT / "demo/native"
        state = dialog11.load(OUT / "demo/session.json")
        self.assertEqual(state["request"], example11.target())
        with TemporaryDirectory() as tmp:
            for graph in (
                import_cq.extract(native / "part.py"),
                import_fc.extract(native / "part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *example11.EDITS]:
                    self.assertTrue(
                        compare_shapes(
                            build(graph, edit or None)[0], oracle(example11.target(), edit)
                        )["ok"]
                    )

    def test_collision_controls(self):
        from cadbench import repair7

        for row in long11_cases.inputs():
            if row["suite"] != "long_labelled":
                continue
            q = row["request"]
            q.get("relations", {}).pop("f2_y", None)
            q["parameters"].update(f2_x=q["parameters"]["f1_x"], f2_y=q["parameters"]["f1_y"])
            check = repair7.verify(q)
            self.assertFalse(check["ok"])
            self.assertIn("overlap", check["reason"])

    def test_probes_do_not_hit_truncation_guard(self):
        from cadbench import language6, model11

        parser = bench11.model()
        prompts = [r["prompt"] for r in wording11.b.read(bench11.BASELINE)]
        prompts.extend(r["text"] for r in wording11.inputs())
        for prompt in prompts:
            for variant in {prompt, language6.normalize(prompt)}:
                try:
                    readings = list(parser.interpretations(variant))
                except ValueError:
                    continue
                for _, text in readings:
                    if model11.eligible(text):
                        self.assertGreaterEqual(len(model11.scan(text)), model11_data.MAX + 1)

    def test_rewrites(self):
        report = json.loads((OUT / "prose.json").read_text())
        self.assertEqual(len(report["rows"]), 9)
        self.assertEqual(bench11.weights(), report["weights"])
        self.assertEqual(wording11.summary(report["rows"]), report["totals"])
        for task, row in zip(prose11.inputs(), report["rows"], strict=True):
            self.assertEqual(task, {k: row[k] for k in task})

    def test_frozen_results(self):
        report = json.loads((OUT / "wording.json").read_text())
        tasks = list(wording11.inputs())
        self.assertEqual(len(tasks), 317)
        self.assertEqual(len(list(long11_cases.inputs())), 45)
        self.assertEqual(wording11.b.fingerprint(tasks), report["inputs_sha256"])
        for task, row in zip(tasks, report["rows"], strict=True):
            self.assertEqual(task, {k: row[k] for k in task})
        self.assertEqual(wording11.summary(report["rows"]), report["totals"])
        self.assertEqual(bench11.weights(), report["weights"])
        history = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(history.pop("scores_sha256"), wording11.b.digest(OUT / "scores.jsonl"))
        self.assertEqual(history, bench11.summary(wording11.b.read(OUT / "scores.jsonl")))
        self.assertEqual((history["n"], history["reused"]), (1249, 0))
        self.assertEqual(
            bench11.check8.run(bench11.model()), json.loads((OUT / "check.json").read_text())
        )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline checks")
    def test_offline(self):
        spec = importlib.util.spec_from_file_location("report11", ROOT / "scripts/gen11-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        stub = (
            STUB.replace("tag,children", "tag,value:'',children")
            + "document.createElementNS=(_,tag)=>create(tag);"
        )
        for page, check in [
            (
                report.render(),
                """
            assert.equal(rows.length,1619);
            $('step').value=3;draw();assert($('action').textContent.includes('neural'));
            $('step').value=6;draw();assert.equal($('drawing').children.length,5);
            assert($('action').textContent.includes('Refused'));
            assert($('dims').children[3].children[3].textContent.includes('depth 4'));
            $('next').onclick();assert($('dims').children[3].children[3].textContent.includes('depth 9.5'));
            $('set').value='long_rewrite';$('filter').value='miss';show();
            assert.equal($('list').children.length,8);
            $('filter').value='';
            $('set').value='long_missing';show();assert.equal($('list').children.length,9);
            const item=$('list').children[0];item.open=true;item.ontoggle();
            assert.equal(JSON.parse(item.children[1].textContent).suite,'long_missing');
            """,
            ),
            (
                (OUT / "demo/initial.html").read_text(),
                """
            assert.equal($('evidence').hidden,false);
            const button=$('anchors').children.map(r=>r.children[0]).find(e=>e.textContent.startsWith('f4_diameter '));
            button.onclick();assert.equal($('assignment').hidden,false);
            assert.equal($('assignment').children.find(e=>e.tag==='table').children.length,6);
            """,
            ),
            (
                (OUT / "demo/review.html").read_text(),
                """
            const changeValue=(k,v)=>{const e=inputs.get(k)[0];e.valueAsNumber=v;e.oninput()};
            changeValue('f1_diameter',12);changeValue('f1_x',-60);changeValue('f3_x',18);
            assert.equal(value('f4_diameter'),25);assert.equal(value('f2_x'),-23);
            assert($('save').disabled);$('confirm').checked=true;draw();$('save').onclick();
            file.text().then(t=>assert.deepEqual(JSON.parse(t).relations,q.request.relations));
            """,
            ),
        ]:
            script = page.split("<script>")[1].split("</script>")[0]
            result = subprocess.run(
                ["node", "-"], input=stub + script + check, text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr[-1200:])
