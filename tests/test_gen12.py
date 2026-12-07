import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from cadbench import (
    affine,
    bench12,
    cad_request,
    chat12,
    dialog11,
    example12,
    gen12,
    import_cq,
    import_fc,
    language12,
    prose11,
    search4,
    wording12,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen12"


def read(name):
    return json.loads((OUT / name).read_text())


class Generation(unittest.TestCase):
    def test_named_references_and_pairs(self):
        rows = list(prose11.inputs())
        for i in (0, 1, 2, 3, 4, 5, 8):
            a = language12.parse(rows[i]["text"])
            self.assertEqual(gen12.replay(a), rows[i]["request"])
        text = rows[0]["text"].replace("(-57, 8)", "(−52.5, 6.25)").replace("221 x 81", "230 × 86")
        q = language12.parse(text)["request"]
        values = affine.expand_parameters(q, {"f1_y": 7})
        self.assertEqual(
            (values["width"], values["f1_x"], values["f2_y"], values["f3_y"]), (230, -52.5, 7, -7)
        )

    def test_grammar_must_consume_request(self):
        text = list(prose11.inputs())[1]["text"]
        for bad in [
            text + " Skip the second pocket.",
            text.replace("first pocket", "pocket that is bigger"),
            text.replace("length 19", "length 19 length 20"),
            text.replace("(-51,-4)", "(-51,)"),
            text.replace("round pocket", "rectangular pocket"),
            text.replace("first window", "feature 7"),
            text.replace("depth 4", "depth 4 inches"),
        ]:
            with self.subTest(text=bad), self.assertRaises(ValueError):
                language12.parse(bad)

    def test_incompatible_operations_cannot_fall_back(self):
        from cadbench import model12

        text = example12.PART.split(". Then link")[0] + "."
        reader = gen12.load()
        for bad in [
            text.replace("Pocket X", "Through pocket X"),
            text.replace("Boss X", "Cut a boss X", 1),
        ]:
            for parse in (reader.inspect, model12.predict, language12.parse):
                with self.subTest(reader=parse), self.assertRaises(ValueError):
                    parse(bad)

    def test_formula_guards(self):
        original = example12.target()
        before = json.dumps(original)
        for commands in [
            ["link feature 1 diameter to feature 2 diameter"],
            ["link hole diameter to feature 3 width"],
            ["link feature 1 diameter to feature 4 height"],
            ["link feature 3 X to feature 4 X"],
            ["set feature 1 diameter to 10"],
            ["link feature 2 X to feature 1 X"] * 2,
        ]:
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                gen12.constrain(original, commands)
        self.assertEqual(json.dumps(original), before)

    def test_numbered_pocket_depth(self):
        q = example12.target()
        result = gen12.constrain(q, ["link depth of feature 6 to half plate thickness minus 1 mm"])
        self.assertEqual(affine.expand_parameters(result, {"thickness": 10})["f6_recess"], 4)
        with self.assertRaises(ValueError):
            gen12.constrain(q, ["link feature 1 depth to plate thickness"])
        changed = dialog11.turn(dialog11.start(q), "Set feature 6 depth to 8 mm")
        self.assertEqual(changed["request"]["parameters"]["f6_recess"], 8)
        self.assertEqual(changed["request"]["parameters"]["depth"], 96)

    def test_formula_correction_record(self):
        rows = read("wording.json")["rows"]
        affected = [r for r in rows if gen12.LINK.search(r["text"])]
        self.assertEqual(len(affected), 6)
        self.assertFalse(
            any(gen12.LINK.search(r["prompt"]) for r in wording12.b.read(bench12.BASELINE))
        )
        changes = read("formula_fix.json")["changes"]
        self.assertEqual(len(changes), 2)
        for pair in changes:
            self.assertIn(pair["after"], affected)
            self.assertEqual(pair["before"]["text"], pair["after"]["text"])
            self.assertIn("numbered feature", pair["before"]["gen12"]["error"])
            if pair["after"]["request"] is None:
                self.assertIn("conflicting", pair["after"]["gen12"]["error"])
            else:
                self.assertEqual(pair["after"]["gen12"]["outcome"], "verified")

    def test_proposal(self):
        a = cad_request.propose(example12.PART, "gen12")
        # CPU kernels can round the final displayed probability digit differently.
        # Only diagnostic scores have a tolerance. All choices, CAD values,
        # candidate order and non-score trace fields remain exact.
        def compare(actual, expected, path=()):
            if isinstance(expected, dict):
                self.assertEqual(actual.keys(), expected.keys(), path)
                for key, value in expected.items():
                    compare(actual[key], value, (*path, key))
            elif isinstance(expected, list):
                self.assertEqual(len(actual), len(expected), path)
                for index, value in enumerate(expected):
                    compare(actual[index], value, (*path, index))
            elif isinstance(expected, float) and "pointers" in path and any(
                key in path for key in ("owners", "sources", "role_score", "sign_score")
            ):
                self.assertAlmostEqual(actual, expected, delta=0.00001000001, msg=path)
            else:
                self.assertEqual(actual, expected, path)

        compare(a, read("demo/proposal.json"))
        self.assertEqual(a["route"], "linked12")
        self.assertEqual(a["trace"]["base"]["route"], "model12")
        self.assertEqual(gen12.replay(a), example12.target())
        self.assertEqual(search4.answer(a, 1)["request"], a["request"])
        with self.assertRaises(ValueError):
            gen12.load(strict=True).inspect(example12.PART)

    def test_rank_is_read_only(self):
        state = dialog11.start(example12.target())
        commands = iter(["/rank pocket depth", "/apply 1", "/quit"])
        lines = []
        with TemporaryDirectory() as d:
            result = chat12.run(state, Path(d) / "chat", lambda _: next(commands), lines.append)
        self.assertEqual(result, state)
        self.assertTrue(any(s.startswith("neural") for s in lines))
        self.assertTrue(any("Run /fit first" in s for s in lines))

    def test_verified_correction(self):
        state = dialog11.load(OUT / "demo/session.json")
        self.assertEqual(state["history"][2]["route"], "neural")
        self.assertEqual(state["history"][-2]["status"], "refused")
        predicted, nearest = read("demo/search.json"), read("demo/nearest.json")
        self.assertEqual(predicted["choices"], nearest["choices"])
        self.assertLess(len(predicted["attempts"]), len(nearest["attempts"]))
        self.assertEqual(state["request"]["parameters"]["f6_recess"], 11.5)
        self.assertEqual(dialog11.turn(state, "undo")["request"]["parameters"]["f6_recess"], 5)

    def test_editable_exports(self):
        native = OUT / "demo/native"
        q = read("demo/session.json")["request"]
        with TemporaryDirectory() as d:
            for graph in (
                import_cq.extract(native / "part.py"),
                import_fc.extract(native / "part.FCStd", Path(d) / "ref.brep"),
            ):
                for edit in [{}, *example12.EDITS]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(q, edit))["ok"]
                    )

    def test_evidence(self):
        report = read("wording.json")
        tasks = list(wording12.inputs())
        self.assertEqual(len(tasks), 372)
        for task, row in zip(tasks, report["rows"], strict=True):
            self.assertEqual(task, {k: row[k] for k in task})
        wording12.check_prior(report["rows"])
        self.assertEqual(wording12.totals(report["rows"]), report["totals"])
        self.assertEqual(bench12.weights(), report["weights"])
        self.assertEqual(wording12.b.fingerprint(tasks), report["inputs_sha256"])
        history = read("summary.json")
        self.assertEqual(history.pop("scores_sha256"), wording12.b.digest(OUT / "scores.jsonl"))
        self.assertEqual(history, bench12.summary(wording12.b.read(OUT / "scores.jsonl")))
        self.assertEqual((history["n"], history["reused"]), (1249, 0))
        self.assertEqual(bench12.check8.run(bench12.model()), read("check.json"))

    @unittest.skipUnless(shutil.which("node"), "Node is needed to exercise the offline controls")
    def test_offline(self):
        spec = importlib.util.spec_from_file_location("report12", ROOT / "scripts/gen12-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        stub = (
            STUB.replace("tag,children", "tag,value:'',children")
            + "document.createElementNS=(_,tag)=>create(tag);"
        )
        for page, check in [
            (
                report.render(),
                """
            assert.equal(rows.length,1621);
            assert.equal($('plate').children.length,17);
            $('step').value=3;draw();assert($('decision').textContent.includes('neural'));
            $('next').onclick();assert($('decision').textContent.includes('Refused'));
            assert($('dimensions').children[6].children[3].textContent.includes('depth 5'));
            $('next').onclick();assert($('dimensions').children[6].children[3].textContent.includes('depth 11.5'));
            $('suite').value='new12_free';show();assert.equal($('list').children.length,10);
            const item=$('list').children[0];item.open=true;item.ontoggle();
            assert.equal(JSON.parse(item.children[1].textContent).suite,'new12_free');
            $('family').value='diagonal';choose();assert.equal($('case').children.length,24);
            """,
            ),
            (
                (OUT / "demo/review.html").read_text(),
                """
            const changeValue=(k,v)=>{const e=inputs.get(k)[0];e.valueAsNumber=v;e.oninput()};
            changeValue('f1_diameter',9);changeValue('f7_x',78);
            assert.equal(value('f6_diameter'),22);assert.equal(value('f6_x'),41);
            $('confirm').checked=true;draw();$('save').onclick();
            file.text().then(t=>assert.deepEqual(JSON.parse(t).relations,q.request.relations));
            """,
            ),
        ]:
            script = page.split("<script>")[1].split("</script>")[0]
            result = subprocess.run(
                ["node", "-"], input=stub + script + check, text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr[-1200:])
