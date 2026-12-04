import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import kernel_data, relative, seat, machining
from cadbench.cad_request import review, route

ROOT = Path(__file__).resolve().parents[1]


class FeatureTests(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(route(relative.DEMO), "relative")
        self.assertEqual(route(seat.DEMO), "seat")
        self.assertEqual(route("A slot and a hole with X and Y coordinates"), "position")
        self.assertEqual(route("Two posts halfway to the edges"), "binding")

    def test_direct_states(self):
        with tempfile.TemporaryDirectory() as d:
            for row in kernel_data.synthetic(2):
                result = kernel_data.verify((Path(d), row))
                self.assertEqual(len(result["states"]), 2)
                self.assertNotEqual(*[s["sha256"] for s in result["states"]])

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_editors(self):
        stub = """
        const assert=require('node:assert/strict'),elements={};
        const create=tag=>({tag,children:[],append(e){this.children.push(e)},replaceChildren(){this.children=[]}});
        const document={createElement:create,getElementById:id=>elements[id]??=create(id)};
        """
        test = """
        assert.equal($('save').disabled,true);
        $('confirm').checked=true;draw();assert.equal($('save').disabled,false);
        if(k){
          const before=holes()[0].x;p.width+=14;change();
          assert.equal(holes().length,4);assert.equal(holes()[0].x,before-7);
          k.mirror='none';change();assert.equal(holes().length,1);
        }else{
          assert.equal(holes()[1].z,3.5);
          p.h1_diameter=8;change();assert.equal(holes()[1].d,8);assert.equal(holes()[1].z,2.5);
          p.h1_mouth=4;change();assert.ok($('errors').textContent);
          p.h1_mouth=13;change();
        }
        assert.equal($('save').disabled,true);
        console.log(JSON.stringify(request()));
        """
        for kind, compiler in [("relative", relative), ("seat", machining)]:
            q = json.loads((ROOT / f"results/{kind}/demo/prediction.json").read_text())
            q.update(mode=kind, prompt="Escape </script> safely")
            with tempfile.TemporaryDirectory() as d:
                html = review(q, Path(d) / "out").read_text()
            self.assertEqual(html.count("</script>"), 1)
            js = html.split("<script>")[1].split("</script>")[0]
            proc = subprocess.run(["node"], input=stub + js + test, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            compiler.compile_graph(json.loads(proc.stdout))
