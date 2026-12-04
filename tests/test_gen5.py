import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import bench5, cad_request, example5, gen4, gen5, import_cq, import_fc, search4
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

OUT = Path(__file__).resolve().parents[1] / "results/gen5"


class Gen5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = gen5.load()

    def test_neural_export(self):
        a = cad_request.propose(example5.PATTERN, "gen5")
        self.assertEqual(a["mode"], "gen5")
        self.assertEqual([t["source"] for t in a["neural_operations"]], ["neural"] * 3)
        self.assertEqual(gen4.replay(a), a["request"])
        r = json.loads((OUT / "demo/request.json").read_text())
        self.assertEqual(a["request"], r | dict(edits=[]))
        with tempfile.TemporaryDirectory() as tmp:
            for graph in (
                import_cq.extract(OUT / "demo/part.py"),
                import_fc.extract(OUT / "demo/part.FCStd", Path(tmp) / "ref.brep"),
            ):
                for edit in [{}, *example5.EDITS]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(r, edit))["ok"]
                    )

    def test_finish_alternatives(self):
        a = self.parser.inspect(example5.CHOICE)
        self.assertTrue(a["clarification"]["required"])
        self.assertEqual(
            {search4.answer(a, i)["request"]["finish"]["edges"] for i in (1, 2)}, {"top", "bottom"}
        )
        with self.assertRaises(ValueError):
            self.parser.inspect(example5.CHOICE.replace("2 mm bevel", "2 mm or 3 mm bevel"))

    def test_explicit_review_retains_override(self):
        a = self.parser.inspect(example5.CLEAR)
        self.assertEqual(a["policy"]["action"], "resolve")
        self.assertFalse(a["clarification"])
        self.assertNotEqual(a["request"], search4.answer(a, 2)["request"])
        self.assertTrue(a["review_required"])

    def test_alias_trace(self):
        a = self.parser.inspect(example5.PATTERN.replace("Tile", "Arrange"))
        self.assertIn("Arrange", a["neural_operations"][1]["original"])
        with self.assertRaises(ValueError):
            self.parser.inspect(example5.PATTERN.replace("Tile", "Do not arrange"))

    def test_counts_separate_actionable_designs(self):
        rows = [
            dict(task=k, gen5=bench5.decision(a, ok))
            for k, a, ok in [
                ("design", dict(request={}), True),
                ("design", dict(request={}, clarification=True, questions=["which"]), True),
                ("ask", dict(request={}, clarification=True, questions=["which"]), True),
                ("reject", {}, True),
                ("design", dict(request={}), False),
            ]
        ]
        self.assertEqual(
            bench5.stats(rows, "gen5"),
            dict(passed=4, direct=1, asked=2, silent_wrong=1, rejected=0, reminders=0),
        )

    @unittest.skipUnless(shutil.which("node"), "Node required to exercise offline editor")
    def test_automatic_and_required_pages(self):
        for prompt, automatic in [(example5.CLEAR, True), (example5.CHOICE, False)]:
            with tempfile.TemporaryDirectory() as tmp:
                page = cad_request.review(self.parser.inspect(prompt), Path(tmp) / "review")
                js = page.read_text().split("<script>")[1].split("</script>")[0]
            check = """
            assert.equal(Boolean($('editor').srcdoc),automatic);
            const options=$('options').children;
            assert.equal(options.length,2);
            options[1].onclick();
            assert.equal($('editor').hidden,false);
            assert($('editor').srcdoc.includes('"selected": 2'));
            """
            result = subprocess.run(
                ["node", "-"],
                text=True,
                input=STUB + "const automatic=" + json.dumps(automatic) + ";" + js + check,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
