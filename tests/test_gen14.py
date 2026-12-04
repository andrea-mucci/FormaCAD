import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest

from cadbench import (
    affine,
    chat13,
    clarify14,
    dialog11,
    example14,
    gen14,
    pattern14,
    spatial14,
    spatial14_eval,
)
from tests.test_unified_review import STUB, TEMPLATE

ROOT = TEMPLATE.parents[1] / "results/gen14"


def read(name):
    return json.loads((ROOT / name).read_text())


class Generation(unittest.TestCase):
    def test_edge_pattern(self):
        a = read("demo/proposal.json")
        q = gen14.replay(a)
        self.assertEqual(q, a["request"])
        self.assertEqual(a["route"], "advanced14")
        p = affine.expand_parameters(q, {"width": 170, "depth": 112, "f1_pitch_y": 55})
        self.assertEqual((p["f1_x"], p["f1_y"], p["f6_x"], p["f6_y"]), (-60, -36, 40, 19))
        state = dialog11.load(ROOT / "demo/session.json")
        self.assertEqual(affine.expand_parameters(state["request"])["f6_x"], 49)
        self.assertEqual(read("audit.json")["verified_files"], 4)
        self.assertEqual(len(read("demo/native/reimport.json")), 4)

    def test_partial_advanced_resume(self):
        prompt = example14.PART.replace("3 columns", "? columns").replace(
            "x spacing 50", "x spacing ?"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replies = iter(["perhaps", "3", "/quit"])
            self.assertIsNone(
                chat13.initial(
                    prompt, root / "first", lambda _: next(replies), lambda _: None, mode="gen14"
                )
            )
            draft = json.loads((root / "first/advanced-001.json").read_text())["advanced"]
            self.assertEqual(draft["answers"], ["3"])
            replies = iter(["1 mm", "undo", "5 cm"])
            a = clarify14.collect(
                gen14.load(),
                root=root / "second",
                read=lambda _: next(replies),
                write=lambda _: None,
                **draft,
            )
            self.assertEqual(gen14.replay(a), read("demo/proposal.json")["request"])
            self.assertEqual(a["trace"]["clarification"]["answers"], ["3", "5 cm"])

    def test_pattern_language(self):
        prompt = (
            "Plate 110 x 90 x 9 mm. Place a through hole 20 mm from the left and 20 mm from the bottom, with diameter 5 mm. "
            "Use two rows separated by 4 cm and three columns spaced 30 mm apart."
        )
        a = gen14.load().inspect(prompt)
        self.assertEqual(len(gen14.replay(a)["features"]), 6)
        self.assertEqual(a["trace"]["original_pattern"], prompt)
        for bad in (
            prompt.replace("two", "several"),
            prompt + " Omit the final hole.",
            prompt.replace("30 mm", "1 mm"),
        ):
            with self.assertRaises(ValueError):
                gen14.load().inspect(bad)

    def test_route_scope(self):
        # The post-benchmark pattern correction must remain disjoint from
        # every previously scored request in these four collections.
        prompts = [
            json.loads(line)["prompt"] for line in (ROOT / "scores.jsonl").read_text().splitlines()
        ]
        for name in ("wording", "language_combined", "fresh"):
            prompts.extend(r["text"] for r in read(name + ".json")["rows"])
        self.assertEqual(len(prompts), 2049)
        self.assertFalse(any(pattern14.TRIGGER.search(t) for t in prompts))

    def test_spatial_order(self):
        for kind, text in zip(("loft", "sweep"), spatial14_eval.DEMO, strict=True):
            a = spatial14.predict(text)
            self.assertEqual(a["operation"], kind)
            self.assertEqual(a["parameters"], read(kind + "/interpretation.json")["parameters"])
            self.assertEqual(
                spatial14.predict(", ".join(reversed(text.split(", "))))["command"], a["command"]
            )
            native = read(kind + "/verification.json")
            self.assertEqual(native["files_passed"], 2)
            for row in native["records"]:
                file = "part.py" if row["format"] == "cadquery" else "part.FCStd"
                self.assertEqual(
                    hashlib.sha256((ROOT / kind / file).read_bytes()).hexdigest(), row["sha256"]
                )
        for _, text, target in spatial14_eval.cases():
            if target is None:
                with self.assertRaises(ValueError):
                    spatial14.predict(text)

    def test_order_reader(self):
        a = read("reader/proposal.json")
        self.assertEqual(a["mode"], "gen14-whole")
        self.assertEqual(a["route"], "model14")
        self.assertEqual(gen14.replay(a), a["request"])
        row = next(r for r in read("language_inputs.json") if r["text"] == a["prompt"])
        self.assertEqual(gen14.load(strict=True).inspect(a["prompt"])["request"], row["request"])

    def test_release(self):
        s = read("summary.json")
        self.assertEqual(s["reused"], 0)
        self.assertEqual(
            s["scores_sha256"], hashlib.sha256((ROOT / "scores.jsonl").read_bytes()).hexdigest()
        )
        for name in ("wording", "language_combined", "fresh"):
            r = read(name + ".json")
            self.assertEqual(r["weights"], s["weights"])
            for row in r["rows"]:
                if row["gen14"]["outcome"] == "verified":
                    self.assertTrue(row["gen14"]["nominal"] and row["gen14"]["edited"])

    @unittest.skipUnless(shutil.which("node"), "Offline controls need Node")
    def test_offline(self):
        report = runpy.run_path(str(TEMPLATE.with_name("gen14-report.py")))["render"]()
        stub = STUB.replace("tag,children", "tag,value:'',children")
        for html, test in [
            (
                report,
                """
            assert.equal(groups.length,30);assert.equal(d.rows.length,2049);
            assert.equal($('matrix').children.length,30);
            $('reader').value='gen13';draw();$('matrix').children[1].onclick();
            $('order').children[2].onclick();assert($('details').children.length>=4);
            $('group').value='Historical';suites();$('next').onclick();assert.equal(page,1);
            $('query').value='unmatched sentence';show();assert.equal($('list').children.length,0);
            """,
            ),
            (
                (ROOT / "demo/initial.html").read_text(),
                """
            const shift=inputs.get('f1_left')[0];shift.valueAsNumber=30;shift.value='30';shift.oninput();
            assert.equal(value('f6_x'),55);assert.equal(request().parameters.f1_left,30);
            $('confirm').checked=true;$('confirm').onchange();assert(!$('save').disabled);
            """,
            ),
        ]:
            js = html.split("<script>")[1].split("</script>")[0]
            subprocess.run(
                ["node", "-"],
                input=stub + "document.getElementById('reader').value='gen14';" + js + test,
                text=True,
                check=True,
            )
