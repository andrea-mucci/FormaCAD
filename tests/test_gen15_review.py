"""Named clarification, replay, offline download guards and legacy routing."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cadbench import affine, cad_request, gen15
from tests.test_unified_review import STUB

PART = """Make a plate:
width: 132 mm
depth: 84 mm
thickness: 8 mm
Add a rectangular opening:
length: 18 mm
height: 9 mm
x: -33 mm
y: 8 mm
Add a circular hole:
diameter: 6 mm
x: 16 mm
y: 8 mm"""


def cli(*args):
    with (
        patch("sys.argv", ["cad_request", *map(str, args)]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        cad_request.main()


class Review(unittest.TestCase):
    def test_saved_answers_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft, first, second = (root / name for name in ("draft", "first", "second"))
            cli("propose", PART, "--mode", "gen15", "--output", draft)
            original = json.loads((draft / "proposal.json").read_text())
            self.assertEqual(original["route"], "sections15")
            self.assertEqual(len(original["pending"]), 1)
            with self.assertRaisesRegex(ValueError, "outstanding"):
                cad_request.export_reviewed(original, root / "bad", [])
            with self.assertRaises(ValueError):
                gen15.answer(original, {"f2_y": "f1_x"})
            with self.assertRaises(ValueError):
                gen15.answer(original | dict(pending=[]), {"f2_y": "f1_y"})
            key = original["pending"][0]["key"]
            for previous, target, answers in (
                (draft, first, {key: "width"}),
                (first, second, {"f2_y": "f1_y"}),
            ):
                cli(
                    "clarify",
                    previous / "proposal.json",
                    "--answers",
                    json.dumps(answers),
                    "--output",
                    target,
                )
            a = json.loads((second / "proposal.json").read_text())
            self.assertEqual(a["pending"], [])
            self.assertEqual(a["trace"]["answers"], {key: "width", "f2_y": "f1_y"})
            self.assertEqual(gen15.replay(a), a["request"])
            self.assertEqual(affine.expand_parameters(a["request"], {"f1_y": 19})["f2_y"], 19)
            self.assertEqual(
                gen15.load().inspect(PART, answers=a["trace"]["answers"])["request"], a["request"]
            )

    @unittest.skipUnless(shutil.which("node"), "Offline review controls need Node")
    def test_browser_download_requires_rebuilt_choices(self):
        draft = cad_request.propose(PART, "gen15")
        resolved = gen15.answer(draft, {draft["pending"][0]["key"]: "width"})
        with tempfile.TemporaryDirectory() as tmp:
            for name, proposal in (("pending", draft), ("answered", resolved)):
                page = cad_request.review(proposal, Path(tmp) / name)
                js = page.read_text().split("<script>")[1].split("</script>")[0]
                checks = """
                const accept=()=>{$('confirm').checked=true;$('confirm').onchange()};
                accept();
                assert.equal($('save').disabled,Boolean(q.pending.length));
                assert.equal($('evidence').hidden,false);
                $('anchors').children[0].children[0].onclick();
                assert($('reading').children.some(e=>e.tag==='mark'));
                const index=q.trace.choices.filter(c=>!c.required).findIndex(c=>c.key==='f2_y');
                const replyMenu=$('optionalFields').children[index].children.at(-1);
                replyMenu.value='f1_y';replyMenu.onchange();accept();
                assert.deepEqual(JSON.parse($('answerJSON').textContent),{f2_y:'f1_y'});
                assert($('save').disabled);$('save').onclick();assert(!file);
                replyMenu.value='';replyMenu.onchange();accept();
                assert.equal($('save').disabled,Boolean(q.pending.length));
                if(!q.pending.length){$('save').onclick();assert(file)}
                """
                subprocess.run(
                    ["node", "-"], input=STUB + js + checks, text=True, check=True, timeout=20
                )

    def test_example_resumes_without_checkpoint(self):
        prompt = (Path(__file__).resolve().parents[1] / "examples/gen15.txt").read_text()
        draft = gen15.load().inspect(prompt)
        self.assertEqual({c["key"] for c in draft["pending"]}, {"f2_diameter", "f3_y"})
        with patch("cadbench.model15.load", side_effect=AssertionError("No weights available")):
            partial = gen15.answer(draft, {"f2_diameter": "f1_diameter"})
            self.assertEqual([c["key"] for c in partial["pending"]], ["f3_y"])
            resolved = gen15.answer(partial, {"f3_y": "f1_y"})
        self.assertFalse(resolved["pending"])
        values = affine.expand_parameters(gen15.replay(resolved), {"f1_y": -11, "f1_diameter": 8})
        self.assertEqual((values["f3_y"], values["f2_diameter"]), (-11, 8))

    def test_existing_prose_route(self):
        prompt = (
            "Plate 110 x 90 x 9 mm. Place a through hole 20 mm from the left and 20 mm "
            "from the bottom, with diameter 5 mm. Use two rows separated by 4 cm and "
            "three columns spaced 30 mm apart."
        )
        parser = gen15.load()
        proposal = parser.inspect(prompt)
        self.assertEqual(proposal["mode"], "gen15")
        self.assertEqual(gen15.replay(proposal), proposal["request"])
        with self.assertRaises(ValueError):
            parser.inspect(prompt, answers={"f2_y": "f1_y"})
