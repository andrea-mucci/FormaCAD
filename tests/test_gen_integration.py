import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import cad_request, gen
from cadbench.gen_affine import cases
from cadbench.unified_geometry import expand_parameters, compile_graph
from tests.test_unified_review import STUB


def nominal(case):
    r = case["target"]
    return dict(
        request=dict(parameters=expand_parameters(r), features=r["features"], edits=[]),
        bindings=[],
        questions=[],
    )


def link(**kwargs):
    return (
        dict(target=4, field="diameter", source=2, source_field="diameter", scale=0.5, offset=0)
        | kwargs
    )


class Integration(unittest.TestCase):
    def test_split(self):
        body = "Plate. Cut on the first feature, X 2 mm, Y 3 mm, diameter 4 mm"
        self.assertEqual(
            gen.split(body + ". Set feature 4 diameter to 0.5 times feature 2 diameter."),
            (body, ["Set feature 4 diameter to 0.5 times feature 2 diameter"]),
        )
        self.assertEqual(
            gen.split(
                body + ". Make the fourth feature diameter half of the second feature diameter"
            )[0],
            body,
        )

    def test_literal_reference_and_new_boss_are_preserved(self):
        class NoTranslation:
            def translate(self, text, kind):
                raise AssertionError(text)

        model = gen.Parser(NoTranslation())
        body, _ = gen.split(next(cases())["prompt"])
        a = model.inspect(body.replace("tallest boss,", "tallest boss top,"))
        self.assertEqual(a["request"]["features"][-1]["parent"], 1)
        b = model.inspect(
            "Plate width 180 mm, depth 100 mm, thickness 10 mm. On the right add a cylindrical boss, center X 48 mm, center Y 0 mm, diameter 36 mm, height 12 mm."
        )
        self.assertEqual(b["request"]["features"][0]["kind"], "boss")
        self.assertEqual(b["route"], "local")

    def test_reject_invalid_predictions(self):
        case = next(cases())
        for bad in [
            dict(scale=2),
            dict(source=5),
            dict(source_field="tilt"),
            dict(scale=float("nan")),
            dict(target=0),
            dict(field="parent"),
            dict(source="plate"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gen.apply_links(nominal(case), [link(**bad)])

    def test_chain(self):
        c = list(cases())[5]
        a = nominal(c)
        gen.apply_links(
            a,
            [
                link(target=2, source="plate", source_field="thickness", scale=1, offset=-4),
                link(offset=3),
                link(field="recess", source="parent", source_field="height"),
            ],
        )
        self.assertEqual(a["request"], c["target"] | dict(edits=[]))
        self.assertEqual(expand_parameters(a["request"], dict(thickness=14))["f4_diameter"], 8)

    @unittest.skipUnless(shutil.which("node"), "Node needed for editor interaction checks")
    def test_editor(self):
        c = list(cases())[5]
        with tempfile.TemporaryDirectory() as tmp:
            page = cad_request.review(
                dict(mode="gen", prompt=c["prompt"], request=c["target"]), Path(tmp) / "page"
            )
            js = page.read_text().split("<script>")[1].split("</script>")[0]
            result = subprocess.run(
                ["node", "-"],
                input=STUB
                + js
                + """
            const h=inputs.get('thickness')[0];h.valueAsNumber=14;h.value='14';h.oninput();
            assert.equal(value('f4_diameter'),8);
            const all=e=>[e,...e.children.flatMap(all)];
            const scale=all($('stock')).find(e=>e['aria-label']==='f4_diameter scale');
            scale.valueAsNumber=0;scale.oninput();$('confirm').checked=true;draw();assert($('save').disabled);
            scale.valueAsNumber=0.4;scale.oninput();assert.equal(value('f4_diameter'),7);
            $('confirm').checked=true;draw();assert(!$('save').disabled);
            console.log(JSON.stringify(request()));
            """,
                capture_output=True,
                text=True,
                check=True,
            )
            r = json.loads(result.stdout)
            compile_graph(r)
            self.assertEqual(expand_parameters(r)["f4_diameter"], 7)
