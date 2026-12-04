import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from cadbench import cad_request, constraints2, gen, links2, wording2
from cadbench.unified_geometry import compile_graph, expand_parameters
from tests.test_unified_review import STUB


class Integration(unittest.TestCase):
    def test_words(self):
        text = wording2.normalize("Baseplate 120 × 80 × 6 mm. Thru hole Ø4 mm, X −10 mm, Y 12 mm.")
        self.assertIn("width 120 mm, depth 80 mm, thickness 6 mm", text)
        self.assertIn("diameter 4 mm", text)
        self.assertIn("X -10 mm", text)
        self.assertEqual(wording2.normalize("box 1 x 2 x 3 mm"), "box 1 x 2 x 3 mm")

    def test_single_after_multi(self):
        c = next(constraints2.cases())
        a = dict(request=c["base"], questions=[], bindings=[])
        for cmd in c["commands"][:2]:
            constraints2.apply(a, constraints2.parse(cmd))
        gen.apply_links(
            a,
            [
                dict(
                    target=4,
                    field="diameter",
                    source=3,
                    source_field="diameter",
                    scale=1,
                    offset=-1,
                )
            ],
        )
        self.assertEqual(expand_parameters(a["request"], {"f1_height": 14})["f4_diameter"], 7)

    def test_language_checkpoint(self):
        from hashlib import sha256

        r = json.loads((links2.OUT / "links.json").read_text())
        self.assertEqual(sha256(links2.WEIGHTS.read_bytes()).hexdigest(), r["sha256"])
        self.assertEqual(
            min(r["history"], key=lambda x: x["validation"]["loss"])["epoch"], r["selected"]
        )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline editor checks")
    def test_multi_editor(self):
        c = next(constraints2.cases())
        with tempfile.TemporaryDirectory() as tmp:
            page = cad_request.review(
                dict(
                    mode="gen2-strict",
                    route="generated",
                    program=[["kind=plate"]],
                    prompt=c["prompt"],
                    request=c["target"],
                ),
                Path(tmp) / "review",
            )
            js = page.read_text().split("<script>")[1].split("</script>")[0]
            script = """
            const edit=(k,n)=>{let el=inputs.get(k)[0];el.valueAsNumber=n;el.value=String(n);el.oninput()};
            edit('f1_x',-40);assert.equal(value('f3_x'),4);
            edit('f2_x',40);assert.equal(value('f3_x'),0);
            edit('f1_height',14);assert.equal(value('f3_diameter'),8);assert.equal(value('f4_diameter'),7);
            const all=e=>[e,...e.children.flatMap(all)];
            const el=all($('stock')).find(e=>e['aria-label']==='f3_diameter scale f2_height');
            el.valueAsNumber=0;el.oninput();$('confirm').checked=true;draw();assert($('save').disabled);
            el.valueAsNumber=.125;el.oninput();assert.equal(value('f4_diameter'),6);
            $('confirm').checked=true;draw();assert(!$('save').disabled);
            console.log(JSON.stringify(request()));
            """
            p = subprocess.run(
                ["node", "-"], input=STUB + js + script, text=True, capture_output=True
            )
            self.assertEqual(p.returncode, 0, p.stderr[-500:])
            r = json.loads(p.stdout)
            compile_graph(r)
            self.assertEqual(expand_parameters(r)["f4_diameter"], 6)
