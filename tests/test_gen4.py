"""Exercise alternate interpretations, review gating, patterned sketches and edited solids."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock
from cadbench import (
    cad_request,
    example4,
    features4,
    gen4,
    human4,
    import_cq,
    import_fc,
    search4,
    segment3,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import compile_graph, expand_parameters, oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen4"


class Gen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gen4.load(segment_weights=segment3.WEIGHTS, intent_weights=human4.WEIGHTS)

    def test_choices(self):
        a = self.model.inspect(example4.AMBIGUOUS)
        self.assertTrue(a["clarification"]["required"])
        self.assertEqual(len(a["candidates"]), 2)
        requests = []
        for i in (1, 2):
            chosen = search4.answer(a, i)
            self.assertIsNone(chosen["clarification"])
            self.assertEqual(chosen["selection"]["selected"], i)
            self.assertTrue(chosen["geometry"]["probe"]["ok"])
            requests.append(chosen["request"])
        self.assertEqual({r["features"][0]["kind"] for r in requests}, {"slot_x", "slot_y"})
        self.assertFalse(compare_shapes(*(oracle(r, {}) for r in requests))["ok"])
        with self.assertRaises(ValueError):
            search4.answer(a, 3)

    def test_private_adviser(self):
        adviser = Mock()
        adviser.predict.return_value = dict(offer=True, label="mirror")
        self.assertEqual(gen4.hint("part", "", adviser), human4.QUESTIONS["mirror"])

    def test_linear_pattern(self):
        a = self.model.inspect(
            "Plate 140 x 80 x 8 mm. Through hole, X 30 mm, Y 0 mm, diameter 6 mm. Repeat feature 1 along X, 3 instances, pitch -30 mm."
        )
        r = a["request"]
        self.assertEqual(len(r["features"]), 3)
        p = expand_parameters(r, dict(pitch_x=-25, f1_x=20))
        self.assertEqual((p["f2_x"], p["f3_x"]), (-5, -30))
        self.assertTrue(
            compare_shapes(
                build(compile_graph(r), dict(pitch_x=-25))[0], oracle(r, dict(pitch_x=-25))
            )["ok"]
        )
        with self.assertRaises(ValueError):
            features4.pattern("Repeat feature 1 along X, 50 instances, pitch 2 mm")
        with self.assertRaises(ValueError):
            self.model.inspect(example4.PLATE.replace("40 mm and Y pitch", "5 mm and Y pitch"))

    def test_native_pattern(self):
        a = self.model.inspect(example4.PLATE)
        request = json.loads((OUT / "demo/request.json").read_text())
        self.assertEqual(gen4.replay(a), request | dict(edits=[]))
        native = json.loads((OUT / "demo/native.json").read_text())
        self.assertEqual(len(native["sketches"]), 6)
        self.assertTrue(all(s["fully_constrained"] for s in native["sketches"]))
        with tempfile.TemporaryDirectory() as tmp:
            for g in [
                import_cq.extract(OUT / "demo/part.py"),
                import_fc.extract(OUT / "demo/part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                for edit in [{}, *example4.EDITS]:
                    self.assertTrue(
                        compare_shapes(build(g, edit or None)[0], oracle(request, edit))["ok"]
                    )

    @unittest.skipUnless(shutil.which("node"), "Node needed for the offline review test")
    def test_review(self):
        def script(page):
            return page.split("<script>")[1].split("</script>")[0]

        choice = script((OUT / "choice/review.html").read_text())
        sketch = script((OUT / "example/review.html").read_text())
        js = (
            STUB
            + """
        {"""
            + choice
            + """
        assert.equal($('editor').srcdoc,undefined);
        const buttons=$('options').children;
        assert.equal(buttons.length,2);
        for(const b of buttons)b.getAttribute=k=>b[k];
        buttons[1].onclick();assert.equal($('editor').hidden,false);
        assert($('editor').srcdoc.includes('"answered"')||$('editor').srcdoc.includes('"selected": 2'));
        buttons[0].onclick();assert.equal(buttons[1]['aria-pressed'],'false');
        }
        {"""
            + sketch
            + """
        assert($('save').disabled);
        assert(plateOutline(160,120,1).includes('rx="4"'));
        const f=r.finish;
        r.finish={...f,kind:'chamfer'};assert(plateOutline(160,120,1).includes('<polygon'));
        r.finish={...f,edges:'bottom'};assert(plateOutline(160,120,1).includes('stroke-dasharray'));
        r.finish=f;
        for(const [k,v] of [['finish_size',5],['pitch_x',43]]){
            const e=inputs.get(k)[0];e.valueAsNumber=v;e.oninput();
        }
        $('confirm').checked=true;draw();assert(!$('save').disabled);
        console.log(JSON.stringify(request()));
        }
        """
        )
        p = subprocess.run(["node", "-"], text=True, input=js, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr[-600:])
        r = json.loads(p.stdout)
        self.assertEqual(r["finish"]["kind"], "fillet")
        self.assertEqual(r["parameters"]["finish_size"], 5)
        self.assertEqual(expand_parameters(r)["f3_x"], 46)
        compile_graph(r)

    def test_untrusted_prompt_is_text(self):
        a = json.loads((OUT / "choice/proposal.json").read_text())
        a["prompt"] = "</script><script>unexpected()</script>"
        with tempfile.TemporaryDirectory() as tmp:
            text = cad_request.review(a, Path(tmp) / "page").read_text()
            self.assertNotIn(a["prompt"], text)
