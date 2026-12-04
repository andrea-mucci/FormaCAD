import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest

from cadbench.hybrid_geometry import compile_graph

ROOT = Path(__file__).resolve().parents[1]
module = runpy.run_path(str(ROOT / "scripts/review-editor.py"))
sample = dict(
    id="sample",
    prompt="private example </script><script>alert(1)</script>",
    tokens="plate @0 @1 @2 bore @3 yposts @3 @4".split(),
    values=[80, 60, 8, 5, 3],
)


def page(row, study):
    with tempfile.TemporaryDirectory() as d:
        source = Path(d) / "input"
        output = Path(d) / "page"
        source.write_text(json.dumps(row))
        module["render"](source, output, study)
        return output.read_text()


def exercise(html, commands):
    # A minimal DOM keeps the JS executable in headless test environments.
    js = html.split("<script>")[1].split("</script>")[0]
    stub = """
    const assert=require('node:assert/strict'), elements=new Map();
    const document={getElementById(id){
        if(!elements.has(id))elements.set(id,{value:'',checked:false,options:[{}],focus(){}});
        return elements.get(id)
    }};
    """
    result = subprocess.run(["node"], input=stub + js + commands, text=True, capture_output=True)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


class ReviewEditorTests(unittest.TestCase):
    def test_payload_is_data_and_study_excludes_solutions(self):
        editor = page(sample, False)
        self.assertEqual(editor.count("<script>"), 1)
        self.assertIn(r"\u003c/script>", editor)
        study = page(sample, True)
        for text in ["private example", '"tokens"', "yposts", "alert(1)"]:
            self.assertNotIn(text, study)
        card = module["card"](sample)
        self.assertEqual(len(card["shape"]["features"]), 3)
        self.assertEqual(
            card["parts"][1]["fields"][0]["group"], card["parts"][2]["fields"][0]["group"]
        )
        with self.assertRaises(ValueError):
            module["card"](dict(sample, values=[80, 60, 8, 5, 5]))

    @unittest.skipUnless(shutil.which("node"), "Node needed for offline JS tests")
    def test_edit_shared_resize_reassignment_clearance_and_review(self):
        output = exercise(
            page(sample, False),
            """
        assert.equal(errors(m).length,0);
        assert.ok(el('preview').innerHTML.includes('<svg'));
        assert.equal(el('save').disabled,true);
        el('confirm').checked=true;el('confirm').onchange();assert.equal(el('save').disabled,false);
        el('v3').oninput({target:{valueAsNumber:6}});
        assert.equal(el('save').disabled,true);
        assert.deepEqual(shapeOf(m).features.map(f=>f.size),[6,6,6]);
        assert.throws(()=>removeSlot(m,3));
        el('added').onclick();el('v5').oninput({target:{valueAsNumber:7}});
        el('ref20').onchange({target:{value:'5'}});
        assert.deepEqual(shapeOf(m).features.map(f=>f.size),[6,7,7]);
        changeOp(m,2,'xposts');
        assert.deepEqual(shapeOf(m).features.map(f=>f.x),[0,-20,20]);
        changeOp(m,1,'pocket');assert.ok(errors(m).length);
        m.ops[1].refs[1]=2;assert.throws(()=>reviewed(m,source));
        m.ops[1].refs[1]=4;assert.deepEqual(errors(m),[]);
        m.values[5]=80;assert.throws(()=>reviewed(m,source));
        m.values[5]=7;
        const result=reviewed(m,source);
        changeOp(m,1,'');removeSlot(m,3);assert.deepEqual(m.ops[2].refs,[4,3]);
        console.log(JSON.stringify(result));
        """,
        )
        result = json.loads(output)
        self.assertFalse(result["geometry_verified"])
        self.assertEqual(result["tokens"], "plate @0 @1 @2 pocket @3 @4 xposts @5 @4".split())
        compile_graph(result["tokens"], result["values"])

    @unittest.skipUnless(shutil.which("node"), "Node needed for offline JS tests")
    def test_form_unit_order_consent_and_omission(self):
        exercise(
            page(sample, True),
            """
        const prompt='Plate thickness 0.8 cm depth 60mm width 80 mm. Bore 5 mm. Two linked posts 3 mm high.';
        assert.equal(checkAnswer(DATA[0],prompt),'');
        assert.ok(checkAnswer(DATA[0],prompt+' 5 mm'));
        assert.ok(checkAnswer(DATA[0],prompt.replace('60mm','60.00000000000001mm')));
        assert.equal(exactMillimetres('0.25','in'),exactMillimetres('6.35','mm'));
        assert.throws(()=>responseRows('abc',true));
        el('answer').oninput({target:{value:prompt}});
        assert.throws(()=>responseRows('abc',false));
        assert.throws(()=>responseRows('',true));
        assert.deepEqual(responseRows('abc',true),[{id:'sample',author_id:'abc',prompt,human_authored:true,consent_local_evaluation:true}]);
        el('alias').value='abc';el('human').checked=true;el('consent').checked=true;refresh();
        assert.equal(el('save').disabled,false);
        el('answer').oninput({target:{value:prompt+' '}});assert.equal(el('save').disabled,true);
        """,
        )
