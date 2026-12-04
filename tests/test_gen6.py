import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import cad_request, example6, gen6, import_cq, import_fc, language6, search4
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

OUT = Path(__file__).resolve().parents[1] / "results/gen6"


class Gen6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gen6.load()

    def test_joined_program_and_unapplied_trial(self):
        a = cad_request.propose(example6.PATTERN, "gen6-whole")
        self.assertEqual(a["trace"]["operations"], ["plate", "rectangle", "line_y", "chamfer_top"])
        self.assertEqual(gen6.replay(a), a["request"])
        self.assertFalse(a["feedback"]["check"]["ok"])
        self.assertAlmostEqual(a["feedback"]["tested"]["pitch_y"], 11.2)
        self.assertEqual(a["request"]["parameters"]["pitch_y"], 16)
        self.assertEqual(a["request"]["edits"], [])
        self.assertTrue(a["review_required"])

    def test_learned_resolution_is_reversible(self):
        a = self.model.inspect(example6.DIRECT)
        self.assertIsNone(a["clarification"])
        self.assertEqual(a["policy"]["learned"]["decision"], "resolve")
        self.assertNotEqual(a["request"], search4.answer(a, 2)["request"])
        with self.assertRaises(ValueError):
            gen6.load(strict=True).inspect(example6.DIRECT)

    def test_required_answer(self):
        a = self.model.inspect(example6.CHOICE)
        self.assertTrue(a["clarification"]["required"])
        self.assertEqual(a["policy"]["learned"]["decision"], "ask")
        self.assertEqual(
            {search4.answer(a, i)["request"]["finish"]["edges"] for i in (1, 2)}, {"top", "bottom"}
        )

    def test_relationships_keep_drivers(self):
        f = language6.relationship
        self.assertEqual(
            f("Feature 3 and feature 5 to share a width, driven by feature 3"),
            "Link feature 5 width to feature 3 width",
        )
        self.assertEqual(
            f("Give feature 6 a recess as deep as its parent is tall"),
            "Link feature 6 recess to parent height",
        )
        self.assertEqual(
            f(
                "The length of feature 5 should be the total of feature 1 side, feature 2 width and feature 3 height"
            ),
            "Set feature 5 length to feature 1 side plus feature 2 width plus feature 3 height",
        )
        conflict = "Feature 3 and feature 5 to share a width, driven by feature 2"
        self.assertEqual(f(conflict), conflict)
        negated = "Do not round off the top perimeter."
        self.assertEqual(language6.normalize(negated), negated)

    def test_native_edits(self):
        r = json.loads((OUT / "demo/request.json").read_text())
        self.assertEqual(r["edits"], example6.EDITS)
        native = json.loads((OUT / "demo/native.json").read_text())
        self.assertEqual(len(native["sketches"]), 3)
        self.assertTrue(all(s["fully_constrained"] for s in native["sketches"]))
        with tempfile.TemporaryDirectory() as tmp:
            for g in (
                import_cq.extract(OUT / "demo/part.py"),
                import_fc.extract(OUT / "demo/part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *example6.EDITS]:
                    self.assertTrue(
                        compare_shapes(build(g, edit or None)[0], oracle(r, edit))["ok"]
                    )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction tests")
    def test_review(self):
        for name, check in [
            (
                "pattern",
                """assert($('trial').textContent.includes('11.2'));assert.equal(p.pitch_y,16);assert($('save').disabled);
                const pitch=inputs.get('pitch_y')[0];pitch.valueAsNumber=20;pitch.oninput();
                $('confirm').checked=true;draw();$('save').onclick();
                file.text().then(s=>assert.equal(JSON.parse(s).parameters.pitch_y,20));""",
            ),
            (
                "direct",
                "assert($('editor').srcdoc);$('options').children[1].onclick();assert($('editor').srcdoc.includes('selected'))",
            ),
            (
                "choice",
                """assert(!$('editor').srcdoc);
                for(const [i,edge] of ['top','bottom'].entries()){
                    $('options').children[i].onclick();
                    const code=$('editor').srcdoc.split('<script>')[1].split('</script>')[0];
                    require('node:vm').runInNewContext(code+";assert.equal(request().finish.edges,edge);",
                      {assert,edge,document,structuredClone,URL,Blob,setTimeout});
                }""",
            ),
        ]:
            js = (OUT / name / "review.html").read_text().split("<script>")[1].split("</script>")[0]
            result = subprocess.run(
                ["node", "-"], input=STUB + js + check, text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr[-1200:])
