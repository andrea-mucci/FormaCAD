"""Exercise the self-contained editor and compile its downloaded request."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

from cadbench.unified_geometry import compile_graph, _instances
from cadbench.general_data import data

TEMPLATE = Path(__file__).resolve().parents[1] / "scripts/unified-review.html"


STUB = """
        const assert=require('node:assert/strict'), elements={};
        let file;
        const create=tag=>({tag,children:[],append(e){this.children.push(e)},
          setAttribute(k,v){this[k]=v},replaceChildren(){this.children=[]},
          click(){assert.equal(this.download,'reviewed.json')}});
        const document={createElement:create,getElementById:id=>elements[id]??=create(id)};
        const URL={createObjectURL(blob){file=blob;return 'local'},revokeObjectURL(){}};
        const setTimeout=fn=>fn();
        """


class UnifiedReviewTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_review(self):
        request = dict(
            parameters=dict(width=120, depth=80, thickness=8, offset=20, bore=6, mouth=12),
            features=[
                dict(
                    kind="countersink",
                    diameter="bore",
                    mouth="mouth",
                    x="offset",
                    y="offset",
                    x_from="right",
                    y_from="bottom",
                    mirror="both",
                ),
                dict(
                    kind="hole",
                    diameter="bore",
                    x="-offset",
                    y=0,
                    x_from="center",
                    y_from="center",
                    mirror="none",
                ),
            ],
            edits=[],
        )
        proposal = dict(
            prompt="Review",
            questions=["Which axis?"],
            warnings=[],
            repairs=[],
            bindings=[],
            request=request,
        )
        html = TEMPLATE.read_text().replace("/*PROPOSAL*/", json.dumps(proposal))
        js = html.split("<script>")[1].split("</script>")[0]
        test = """
        const verify=()=>{$('confirm').checked=true;$('confirm').onchange();return !$('save').disabled};
        const choose=(i,title,v)=>{
          const children=e=>[e,...e.children.flatMap(children)];
          const el=children($('fields').children[i]).find(e=>e['aria-label']===title);
          assert(el.children.some(o=>o.value===v));el.value=v;el.onchange();
        };
        const edit=(key,n)=>{
          const el=inputs.get(key)[0];el.valueAsNumber=n;el.value=String(n);el.oninput();
        };
        assert.equal($('questions').hidden,false);
        assert.equal($('choices').children[0].textContent,'Which axis?');
        assert($('save').disabled);assert(verify());
        assert.deepEqual(instances().map(a=>[a.x,a.y]),[[40,-20],[40,20],[-40,-20],[-40,20],[-20,0]]);
        assert.equal(instances()[0].recess,3);
        edit('width',140);assert($('save').disabled);assert.equal(instances()[0].x,50);
        edit('bore',8);assert.equal(inputs.get('bore')[1].value,'8');
        assert.equal(instances()[0].recess,2);
        choose(0,'Profile','depth');edit(r.features[0].recess,8);assert(!verify());
        choose(0,'Profile','angle');assert(verify());
        choose(1,'Feature 2 diameter parameter','@');edit('bore',7);
        assert.equal(instances().at(-1).diameter,8);
        choose(1,'Feature 2 y parameter','@');edit(r.features[1].y,4);
        choose(1,'Feature 2 y parameter','0');
        choose(1,'Repeat','y');assert(!verify());choose(1,'Repeat','none');
        choose(0,'X origin','left');assert.equal(instances()[0].x,-50);
        for(const k of Object.keys(kinds)){
          choose(1,'Operation',k);assert(verify(),k);
        }
        choose(1,'Operation','recessed_boss');
        edit(r.features[1].height,5);
        edit(r.features[1].recess,10);assert(verify());
        assert.match($('centers').children.at(-1).textContent,/floor 3$/);
        edit(r.features[1].height,2);assert(!verify());
        choose(1,'Operation','bored_boss');assert(verify());
        edit(r.features[1].bore,instances().at(-1).diameter);assert(!verify());
        choose(1,'Operation','tilted_y');choose(1,'Repeat','x');
        const tilt=r.features[1].angle;
        const menus=$('fields').children[1].children.filter(e=>e.className==='row').map(e=>e.children.at(-1));
        assert(!menus[0].children.some(o=>o.value===tilt));
        assert(!menus.at(-1).children.some(o=>o.value==='width'));
        edit(tilt,-46);assert(!verify());
        edit(tilt,-45);assert(verify());
        let pair=instances().slice(-2);
        assert.deepEqual(pair.map(a=>a.angle),[-45,45]);
        assert(Math.abs(pair[0].dx-8)<1e-8&&Math.abs(pair[1].dx+8)<1e-8);
        assert.match($('plan').innerHTML,/<ellipse/);
        edit('thickness',22);assert(!verify()); // mirrored paths would meet
        edit('thickness',8);
        choose(1,'Repeat','none');choose(1,'Operation','tilted_x');
        assert(Math.abs(instances().at(-1).dy+8)<1e-8);
        edit(tilt,0);assert(verify());
        edit(tilt,45);edit('depth',18);assert(!verify());
        edit('depth',80);assert(verify());
        choose(1,'Operation','slot_y');
        assert(instances().at(-1).h>instances().at(-1).w);
        edit(r.features[1].width,NaN);assert(!verify());
        edit(r.features[1].width,5);
        $('add').onclick();assert($('save').disabled);
        $('fields').children[2].children.at(-1).onclick();
        assert(verify());$('save').onclick();file.text().then(console.log);
        """
        proc = subprocess.run(
            ["node"], input=STUB + js + test, text=True, capture_output=True, timeout=20
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        reviewed = json.loads(proc.stdout)
        self.assertEqual(reviewed["features"][1]["x"], "-offset")
        self.assertNotIn("f1_recess", reviewed["parameters"])
        compile_graph(reviewed)

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_advanced_views_and_edits(self):
        rows = [row for row in data() if row["split"] == "advanced"]
        self.assertTrue(rows)
        template = TEMPLATE.read_text().split("<script>")[1].split("</script>")[0]
        js = template.replace("/*PROPOSAL*/", "proposal")
        check = """
        $('confirm').checked=true;draw();
        assert(!$('save').disabled,JSON.stringify($('errors').children));
        assert.deepEqual(request(),{...proposal.request,edits:[]});
        assert.deepEqual(instances().map(a=>[a.kind,a.x,a.y,a.angle??null]),proposal.expected);
        """
        cases = []
        for row in rows:
            request = row["request"]
            for patch in [{}, *request["edits"]]:
                params = request["parameters"] | patch
                cases.append(
                    dict(
                        request=dict(request, parameters=params),
                        expected=[
                            [kind, x, y, sizes.get("angle")]
                            for kind, x, y, sizes in _instances(request, params)
                        ],
                    )
                )
        program = STUB + "for(const proposal of " + json.dumps(cases) + "){" + js + check + "}"
        proc = subprocess.run(["node"], input=program, text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1600:])
