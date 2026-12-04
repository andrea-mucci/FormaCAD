import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench.cad_request import review
from cadbench.placement import compile_graph


class PositionReviewTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node needed for offline interaction test")
    def test_change_coordinate_and_direction(self):
        root = Path(__file__).resolve().parents[1]
        r = json.loads((root / "results/position/demo/prediction.json").read_text())
        r.update(mode="position", prompt="Unsafe markup </script> must remain text")
        with tempfile.TemporaryDirectory() as d:
            html = review(r, Path(d) / "proposal").read_text()
        self.assertEqual(html.count("</script>"), 1)
        js = html.split("<script>")[1].split("</script>")[0]
        stub = """
        const assert=require('node:assert/strict'),elements={},controls=[];
        const create=tag=>({tag,children:[],append(e){this.children.push(e);controls.push(e)}});
        const document={createElement:create,getElementById:k=>elements[k]??=create(k)};
        """
        test = """
        assert.equal($('save').disabled,false);
        assert.ok($('view').innerHTML.includes('<rect'));
        const x=controls.filter(c=>c.tag==='input')[4];
        x.valueAsNumber=500;x.oninput();assert.equal($('save').disabled,true);
        x.valueAsNumber=-21;x.oninput();assert.equal($('save').disabled,false);
        const direction=controls.find(c=>c.tag==='select');
        direction.value='slot_y';direction.onchange();
        console.log(JSON.stringify(r));
        """
        result = subprocess.run(["node"], input=stub + js + test, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        request = json.loads(result.stdout)
        self.assertEqual(request["openings"][1]["kind"], "slot_y")
        self.assertEqual(request["parameters"]["f1_x"], -21)
        compile_graph(request)
