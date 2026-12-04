import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from cadbench import (
    bench10,
    cad_request,
    chat10,
    dialog10,
    example9,
    example10,
    gen10,
    wording9,
    wording10,
)
from tests.test_unified_review import STUB

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen10"


class Integration(unittest.TestCase):
    def test_whole_reader_and_replay(self):
        a = cad_request.propose(example9.PART, "gen10-whole")
        self.assertEqual(a["route"], "model10")
        self.assertEqual(a["trace"]["checkpoint_role"], "dimension checkpoint")
        self.assertEqual(gen10.replay(a), example9.target())
        self.assertTrue(a["review_required"])
        self.assertIsNone(a["clarification"])

    def test_chat_pending_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = []
            commands = iter(["/fields", "set diameter to 1 cm", "/quit"])
            state = chat10.run(
                dialog10.start(example9.target()),
                root / "a",
                lambda _: next(commands),
                messages.append,
            )
            self.assertTrue(any("f1_diameter =" in line for line in messages))
            self.assertEqual(state["status"], "ask")
            folder = root / "a/turn-001"
            self.assertFalse((folder / "preview").exists())
            commands = iter(["f1_diameter", "increase it by 1 mm", "/quit"])
            final = chat10.run(
                dialog10.load(folder / "session.json"),
                root / "b",
                lambda _: next(commands),
                messages.append,
            )
            self.assertEqual(final["request"]["parameters"]["f1_diameter"], 11)
            self.assertEqual(final["history"][-1]["changed_mm"]["f3_diameter"], 11)
            self.assertTrue((root / "b/turn-003/preview/review.html").exists())
            with self.assertRaises(FileExistsError):
                chat10.run(final, root / "b")

    def test_conversation_from_prompt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "chat"
            example10.build(root)
            self.assertEqual(
                json.loads((root / "turn-006/session.json").read_text())["request"],
                json.loads((OUT / "conversation/session.json").read_text())["request"],
            )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_snapshot_editor(self):
        page = (OUT / "conversation/review.html").read_text()
        script = page.split("<script>")[1].split("</script>")[0]
        check = """
        function editInput(key,v){const input=inputs.get(key)[0];input.valueAsNumber=v;input.oninput()}
        editInput('f1_x',-42);editInput('f3_x',44);editInput('f1_y',8);editInput('f1_diameter',14);
        assert.equal(value('f2_x'),3);assert.equal(value('f2_y'),8);
        assert.equal(value('f3_y'),-6);assert.equal(value('f3_diameter'),29);
        assert($('save').disabled);$('confirm').checked=true;draw();$('save').onclick();
        file.text().then(t=>assert.deepEqual(JSON.parse(t).relations,q.request.relations));
        """
        run = subprocess.run(
            ["node", "-"], input=STUB + script + check, text=True, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr[-1200:])

    def test_published_cases(self):
        result = json.loads((OUT / "wording.json").read_text())
        rows = result["rows"]
        tasks = list(wording10.inputs())
        self.assertEqual(len(tasks), 272)
        self.assertEqual(bench10.base.b.fingerprint(tasks), result["inputs_sha256"])
        for task, row in zip(tasks, rows, strict=True):
            self.assertEqual(task, {k: row[k] for k in task})
        self.assertEqual(wording9.summary(rows, wording10.VERSIONS), result["totals"])
        self.assertEqual(wording10.paired(rows), result["paired"])
        self.assertEqual(result["weights"], bench10.weights())
        history = bench10.summary(bench10.base.b.read(OUT / "scores.jsonl"))
        expected = json.loads((OUT / "summary.json").read_text())
        expected.pop("scores_sha256")
        self.assertEqual(history, expected)
        self.assertEqual((history["n"], history["reused"]), (1249, 0))
        self.assertEqual(
            bench10.check8.run(bench10.model()), json.loads((OUT / "check.json").read_text())
        )

    @unittest.skipUnless(shutil.which("node"), "Node required for offline interaction checks")
    def test_offline_report(self):
        spec = importlib.util.spec_from_file_location("report10", ROOT / "scripts/gen10-report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        script = report.render().split("<script>")[1].split("</script>")[0]
        stub = (
            STUB.replace("tag,children", "tag,value:'',children")
            + "document.createElementNS=(_,tag)=>create(tag);"
        )
        check = """
        assert.equal(rows.length,1521);
        $('step').value=6;draw();
        assert.equal($('drawing').children.length,4);
        assert.equal($('rules').children.length,4);
        assert($('delta').textContent.includes('f3_diameter'));
        $('set').value='measure_mixed';show();
        assert.equal($('list').children.length,8);
        const item=$('list').children[0];item.open=true;item.ontoggle();
        assert.equal(JSON.parse(item.children[1].textContent).suite,'measure_mixed');
        $('set').value='';$('filter').value='wrong';show();
        assert(!$('count').textContent.startsWith('0 '));
        """
        run = subprocess.run(
            ["node", "-"], input=stub + script + check, text=True, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr[-1200:])
