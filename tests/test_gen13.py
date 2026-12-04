import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cadbench import affine, chat13, dialog11, draft13, gen13, spatial13, search4
from tests.test_unified_review import STUB, TEMPLATE

RESULTS = TEMPLATE.parents[1] / "results/gen13"
PLATE = "Plate 100 x 60 x 8 mm. Hole at (-25,0) diameter 6. Hole at (25,0)"


class Conversation(unittest.TestCase):
    def test_length_or_source(self):
        state = draft13.rebuild(PLATE)
        with self.assertRaises(draft13.AmbiguousNumber):
            draft13.turn(state, "1")
        self.assertEqual(state["trace"]["answers"], [])
        fixed = draft13.turn(state, "1 mm")["request"]
        linked = draft13.turn(state, "same as feature 1")
        self.assertEqual(fixed["parameters"]["f2_diameter"], 1)
        self.assertEqual(
            affine.expand_parameters(linked["request"], {"f1_diameter": 9})["f2_diameter"], 9
        )
        self.assertEqual(draft13.turn(linked, "undo"), state)

    def test_declared_units_and_invalid_last_reply(self):
        s = draft13.rebuild("Plate 10 x 6 x ? cm. Pocket at (0,0) diameter 8 depth ? cm")
        s = draft13.turn(s, "1")
        with self.assertRaises(ValueError):
            draft13.turn(s, "2")
        q = draft13.turn(s, "4 mm")["request"]
        self.assertEqual(q["parameters"]["thickness"], 10)
        self.assertEqual(q["parameters"]["f1_recess"], 4)

    def test_deferred_and_incomplete_link(self):
        s = draft13.rebuild(PLATE + " diameter same as feature.")
        with self.assertRaises(ValueError):
            draft13.turn(s, "6 mm")
        self.assertEqual(
            draft13.turn(s, "feature 1")["request"],
            draft13.rebuild(PLATE + ". Set feature 2 diameter same as feature 1.")["request"],
        )

    def test_resume_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertIsNone(
                chat13.initial(PLATE, path / "first", lambda _: "/quit", lambda _: None)
            )
            state = draft13.rebuild(**json.loads((path / "first/answers-000.json").read_text()))
            answers = iter(["1", "same as feature 1"])
            messages = []
            a = chat13.clarify(state, path / "next", lambda _: next(answers), messages.append)
            self.assertTrue(any("live link" in x for x in messages))
            self.assertEqual(gen13.replay(a), a["request"])
            self.assertIsNone(chat13.approve(a, path / "review", lambda _: "no", messages.append))

    def test_rephrase_after_invalid_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answers = iter([PLATE, "7 mm"])
            a = chat13.initial(
                PLATE + " diameter 150 mm", root / "draft", lambda _: next(answers), lambda _: None
            )
            rejected = json.loads((root / "unresolved-000.json").read_text())
            self.assertTrue(rejected["hints"])
            self.assertEqual(a["request"]["parameters"]["f2_diameter"], 7)

    def test_candidate_choice(self):
        a = draft13.proposal(draft13.rebuild(PLATE, ["5 mm"]))
        b = draft13.proposal(draft13.rebuild(PLATE, ["7 mm"]))
        choice = search4.select([a, b], 2, [], PLATE)
        choice["mode"] = "gen13"
        for c in choice["candidates"]:
            c["mode"] = "gen13"
        with tempfile.TemporaryDirectory() as tmp:
            answers = iter(["9", "2", "accept"])
            state = chat13.approve(
                choice, Path(tmp) / "choose", lambda _: next(answers), lambda _: None
            )
            self.assertEqual(dialog11.reviewed(state), b["request"])

    def test_routing(self):
        prose = "Plate 118 x 68 x 9 mm. Make a 9 mm hole through at (-31, 7). To its right put a 17 by 11 through window centred on X 22. Keep the two centres aligned in Y when I move the hole."
        self.assertFalse(draft13.dedicated(prose))
        parser = gen13.load()
        a = parser.inspect(PLATE + " diameter 6")
        self.assertEqual(a["route"], "draft13")
        self.assertEqual(a["mode"], "gen13")
        for suffix in [
            " diameter 6 repeat 2 along X pitch 1",
            " diameter 6 repeat 22 along Y pitch 5",
            " diameter 6 repeat 2 along X pitch 10 ignoring the plate",
        ]:
            with self.assertRaises(ValueError):
                parser.inspect(PLATE + suffix)

    def test_spatial(self):
        for name, prompt, count in [("loft", spatial13.LOFT, 12), ("sweep", spatial13.SWEEP, 8)]:
            root = RESULTS / name
            p = spatial13.parse(prompt)
            self.assertEqual(spatial13.source(p), (root / "source.py").read_text())
            self.assertTrue(spatial13.reference(p).isValid())
            self.assertEqual(
                json.loads((root / "verification.json").read_text())["comparisons_passed"], count
            )
        for bad in [
            spatial13.LOFT + " plus a hole",
            spatial13.SWEEP.replace("5 mm", "50 mm"),
            "exec('pass')",
        ]:
            with self.assertRaises(ValueError):
                spatial13.parse(bad)

    def test_demo(self):
        root = RESULTS / "demo"
        a = json.loads((root / "proposal.json").read_text())
        self.assertEqual(gen13.replay(a), a["request"])
        q = dialog11.reviewed(dialog11.load(root / "session.json"))
        self.assertEqual(q["parameters"]["thickness"], 12.5)
        p = affine.expand_parameters(q, {"f1_pitch_x": 43})
        self.assertEqual((p["f6_x"], p["f6_recess"]), (36, 12))

    @unittest.skipUnless(shutil.which("node"), "Offline editor needs Node")
    def test_editor(self):
        js = (RESULTS / "demo/review.html").read_text().split("<script>")[1].split("</script>")[0]
        test = """
        const pitch=inputs.get('f1_pitch_x')[0];
        pitch.valueAsNumber=43;pitch.value='43';pitch.oninput();
        assert.equal(value('f6_x'),36);
        assert.equal(request().parameters.f1_pitch_x,43);
        $('confirm').checked=true;$('confirm').onchange();assert(!$('save').disabled);
        """
        subprocess.run(["node", "-"], input=STUB + js + test, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Offline report needs Node")
    def test_report(self):
        import runpy

        render = runpy.run_path(str(TEMPLATE.with_name("gen13-report.py")))["render"]
        js = render().split("<script>")[1].split("</script>")[0]
        test = """
        assert.equal(d.rows.length,1809);
        assert.equal($('fresh').children.length,5);
        assert.equal($('list').children.length,20);
        $('next').onclick();assert.equal(page,1);
        $('group').value='Earlier wording';suites();
        $('filter').value='gain';show();assert.equal($('list').children.length,2);
        $('query').value='nonexistent request';show();assert.equal($('list').children.length,0);
        """
        subprocess.run(
            ["node", "-"],
            input=STUB.replace("tag,children", "tag,value:'',children") + js + test,
            text=True,
            check=True,
        )

    def test_evidence(self):
        import hashlib

        def read(name):
            return json.loads((RESULTS / name).read_text())

        summary = read("summary.json")
        self.assertEqual(summary["reused"], 0)
        self.assertEqual(
            summary["scores_sha256"],
            hashlib.sha256((RESULTS / "scores.jsonl").read_bytes()).hexdigest(),
        )
        q = read("clarify.json")
        self.assertEqual(sum(bool(x.get("followup")) for x in q["prior"]["rows"]), 6)
        for key in ("prior", "patterns"):
            self.assertEqual(q[key]["passed"], q[key]["n"])
        for name in ("loft", "sweep"):
            for row in read(name + "/verification.json")["records"]:
                file = "part.py" if row["format"] == "cadquery" else "part.FCStd"
                self.assertEqual(
                    row["sha256"], hashlib.sha256((RESULTS / name / file).read_bytes()).hexdigest()
                )

    @unittest.skipUnless(shutil.which("node"), "Evidence interaction needs Node")
    def test_reader_example(self):
        root = RESULTS / "reader"
        saved = json.loads((root / "proposal.json").read_text())
        self.assertEqual(saved["route"], "model13")
        a = gen13.load().inspect(saved["prompt"])
        self.assertEqual(gen13.replay(a), saved["request"])
        js = (root / "review.html").read_text().split("<script>")[1].split("</script>")[0]
        test = """
        assert.equal($('evidence').hidden,false);
        assert.equal($('reading').textContent,q.prompt);
        assert($('anchors').children.length>10);
        for(const row of $('anchors').children)row.children[0].onclick();
        assert($('reading').children.length>0);
        """
        subprocess.run(["node", "-"], input=STUB + js + test, text=True, check=True)
