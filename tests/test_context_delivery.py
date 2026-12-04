"""Check the shipped editable example, language adapter and review UI."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import cad_request, context_language, import_fc, import_cq
from cadbench.context_links import cases
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

OUT = Path(__file__).resolve().parents[1] / "results/context"


class Delivery(unittest.TestCase):
    def test_paraphrase_review(self):
        c = next(cases())
        text = c["prompt"].replace("tallest boss", "boss with the greatest height")
        a = cad_request.propose(text, "context-language")
        self.assertEqual(a["prompt"], text)
        self.assertEqual(a["normalized_prompt"], c["prompt"])
        self.assertEqual(a["request"], c["target"] | dict(edits=[]))
        self.assertTrue(a["repairs"])
        self.assertEqual(
            cad_request.propose(c["prompt"], "context-ranked")["request"], a["request"]
        )
        ambiguous = "on the boss with the greatest height or diameter, local X 3 mm"
        self.assertEqual(context_language.normalize(ambiguous), (ambiguous, []))

    def test_shared_edits_after_reimport(self):
        r = next(cases())["target"]
        d = OUT / "demo"
        with tempfile.TemporaryDirectory() as tmp:
            for g in [
                import_fc.extract(d / "part.FCStd", Path(tmp) / "source.brep"),
                import_cq.extract(d / "part.py"),
            ]:
                self.assertEqual(g["metadata"]["frame_features"], r["features"])
                for edit in r["edits"]:
                    self.assertTrue(compare_shapes(oracle(r, edit), build(g, edit)[0])["ok"])

    @unittest.skipUnless(shutil.which("node"), "Node needed to check the offline editor")
    def test_editor(self):
        c = next(cases())
        a = cad_request.propose(c["prompt"], "context")
        with tempfile.TemporaryDirectory() as tmp:
            page = cad_request.review(a, Path(tmp) / "review")
            js = page.read_text().split("<script>")[1].split("</script>")[0]
            result = subprocess.run(
                ["node", "-"],
                input=STUB
                + js
                + """
            assert.equal(inputs.get('f1_height').length,2);
            const h=inputs.get('f1_height')[0];h.valueAsNumber=6;h.value='6';h.oninput();
            assert.equal(inputs.get('f1_height')[1].value,'6');
            assert.equal(request().features[3].parent,1);
            assert($('sources').children.some(e=>e.textContent.includes('tallest')));
            console.log(JSON.stringify(request()));
            """,
                capture_output=True,
                text=True,
                check=True,
            )
            r = json.loads(result.stdout)
            self.assertEqual(r["parameters"]["f1_height"], 6)
            self.assertEqual(r["features"], c["target"]["features"])
