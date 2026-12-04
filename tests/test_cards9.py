"""Check generated assignments and simulated form mechanics. No volunteer data."""

import hashlib
from html import unescape
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cadbench import cards9 as c
from tests.test_unified_review import STUB


class Cards(unittest.TestCase):
    def test_order_and_family_separation(self):
        a, b = [list(c.families(k, 901)) for k in ("train", "test")]
        self.assertEqual(len({c.schema.order(req) for _, req in a + b}), 8)
        self.assertEqual(len({name for name, _ in a + b}), 8)
        self.assertEqual(a, list(c.families("train", 901)))
        changed = list(c.families("train", 902))
        self.assertNotEqual(a, changed)
        self.assertEqual([name for name, _ in a], [name for name, _ in changed])

    @patch.object(c, "public_graphs", return_value=[])
    def test_assignment_and_geometry(self, _public):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "kit"
            report = c.generate(["AA", "BB"], ["CC"], 1, 901, out)
            self.assertEqual(json.loads((out / "manifest.json").read_text()), report)
            rows = report["assignments"]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["request"], rows[1]["request"])
            for row in rows:
                data = (out / row["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                page = data.decode()
                self.assertIn("<svg ", page)
                self.assertIn('id="checked_graph" type="checkbox" required', page)
                self.assertNotRegex(page, r"<input[^>]*\schecked(?:[\s=>])")
                self.assertRegex(page, r'<textarea id="text" [^>]*></textarea>')
                self.assertIn(f'value="{row["split"]}" selected', page)
                self.assertIn(f'readonly value="{row["author"]}"', page)
                target = unescape(
                    page.split('<textarea id="request" readonly>')[1].split("</textarea>")[0]
                )
                self.assertEqual(json.loads(target), row["request"])
                self.assertEqual(set(row["verified_edit"]), set(row["request"]["parameters"]))
            with self.assertRaises(ValueError):
                c.generate(["AA"], ["BB"], 1, 901, out)

    def test_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "kit"
            for writer in ("aa", "../oops", "x"):
                with self.assertRaises(ValueError):
                    c.generate(["AA"], [writer], 1, 901, out)
            req = next(c.families("train", 901))[1]
            with patch.object(c, "public_graphs", return_value=[c.schema.graph_key(req)]):
                with self.assertRaisesRegex(ValueError, "public graph"):
                    c.generate(["AA"], ["BB"], 1, 901, out)
            self.assertFalse(out.exists())

    @unittest.skipUnless(shutil.which("node"), "Node needed to exercise the offline form")
    def test_simulated_download_accepted_by_intake(self):
        layout, req = next(c.families("test", 901))
        page = c.render("test", "AB", layout, req)
        js = page.split("<script>")[1].split("</script>")[0]
        values = dict(
            author="AB",
            layout=layout,
            split="test",
            request=json.dumps(req),
            text="Simulated form mechanics",
        )
        stub = STUB.replace("reviewed.json", f"formacad-AB-{layout}.jsonl")
        stub += (
            "for(const [k,v] of Object.entries("
            + json.dumps(values)
            + "))document.getElementById(k).value=v;"
        )
        stub += "document.getElementById('form').checkValidity=()=>['checked_graph','human_authored','rights_confirmed','consent_local_use'].every(k=>document.getElementById(k).checked);"
        check = """
        assert.equal(el('save').disabled,true);
        for(const k of flags)el(k).checked=true;
        refresh(false);assert.equal(el('save').disabled,true);
        el('checked_graph').checked=true;refresh(false);assert.equal(el('save').disabled,false);
        el('form').onsubmit({preventDefault(){}});
        file.text().then(t=>process.stdout.write(t));
        """
        run = subprocess.run(
            ["node", "-"], input=stub + js + check, text=True, capture_output=True, check=True
        )
        original, row = c.intake.validate(json.loads(run.stdout), "test")
        self.assertEqual(original["layout"], layout)
        self.assertEqual(row["request"], req)
