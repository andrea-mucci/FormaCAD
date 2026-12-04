"""All contributor responses below are synthetic fixtures and never enter released fits."""

import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cadbench import (
    human12 as h,
    human12_cards as cards,
    human12_data as data,
    human12_intake as intake,
)


def response(layout, writer):
    card = next(c for c in cards.cards() if c["layout"] == layout)
    req = card["request"]
    p = req["parameters"]
    row = dict(
        schema=cards.SCHEMA,
        author=writer,
        layout=layout,
        split=card["split"],
        design_sha256=cards.identity(card),
    ) | dict.fromkeys(cards.FLAGS, True)
    if row["split"] == "test":
        return row | dict(text="Secretword wording outside the model grammar.")
    dims = " x ".join(f"[[{k}:{p[k]}]]" for k in ("width", "depth", "thickness"))
    parts = ["[[plate:Plate]] " + dims + " mm"]
    for i, f in enumerate(req["features"], 1):
        op = f["kind"]
        fields = [
            f"[[f{i}:"
            + dict(rectangle="window", hole="hole", boss="boss", pocket="pocket")[op]
            + "]]"
        ]
        for role in intake.model12.m.w.FIELDS[op]:
            key = f[role]
            if key in p:
                value = str(p[key])
            else:
                ref = req["relations"][key]
                value = (
                    ("opposite of" if ref["scale"] < 0 else "same as")
                    + " feature "
                    + ref["source"][1]
                )
            fields.append(("depth" if role == "recess" else role) + f" [[{key}:{value}]]")
        parts.append(" ".join(fields))
    marked = ". ".join(parts) + "."
    text = re.sub(r"\[\[\w+:(.+?)\]\]", r"\1", marked)
    return dict(submission=row | dict(text=text), marked=marked, reviewed=True)


class Historical(unittest.TestCase):
    def test_declarations(self):
        py = '''def shape(size, offset):
    """Dimensions.

    Parameters
    ----------
    size : float
      Overall size
    missing : float
      Not declared
    offset : float
      Horizontal shift

    Returns
    -------
    size : float
      Ignore
    """
    raise RuntimeError
'''
        js = """/**
 * @param {Array} [options.origin=[0,0]] - Centre
 * @param {Number} [options.d=3] - Bore
 * @param {Number} [options.bad=3] - Ignore
 */
const shape = (options) => {
  const defaults = { origin: [0,0], d: 3 }
}"""
        self.assertEqual(
            [(k, line) for _, line, k, _ in data.trimesh(py)], [("size", 7), ("offset", 11)]
        )
        self.assertEqual([(k, line) for _, line, k, _ in data.jscad(js)], [("origin", 2), ("d", 3)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "JSCAD/input"
            path.parent.mkdir()
            path.write_text(js)
            with self.assertRaisesRegex(ValueError, "Changed historical"):
                data.fetch("JSCAD/input", "bad", Path(directory))

    def test_release(self):
        report = json.loads(h.OUT.read_text())
        self.assertEqual(report["weights_sha256"], h.digest(h.WEIGHTS))
        self.assertEqual(report["gen11_sha256"], h.digest(h.old.WEIGHTS))
        self.assertEqual(report["pins_sha256"], [h.digest(data.old.PINS), h.digest(data.PINS)])
        train = [r for r in report["rows"] if r["project"] in data.TRAIN]
        self.assertEqual(len(train), 2769)
        hashes = {r["text_sha256"] for r in train}
        self.assertEqual(len(hashes), len(train))
        self.assertFalse(any("text" in r for r in report["rows"]))
        for project, modes in report["evaluation"].items():
            held = [r for r in report["rows"] if r["project"] == project]
            self.assertFalse(hashes.intersection(r["text_sha256"] for r in held))
            for mode, methods in modes.items():
                for method, expected in methods.items():
                    rows = [r[mode][method] for r in held]
                    self.assertEqual(
                        expected,
                        dict(
                            n=len(rows),
                            correct=sum(r["correct"] for r in rows),
                            tied=sum(r["tied"] for r in rows),
                            unique_correct=sum(r["correct"] and not r["tied"] for r in rows),
                        ),
                    )
        edits = [r["edit"] for r in report["rows"] if r.get("edit", {}).get("status") == "rebuilt"]
        self.assertEqual(len(edits), report["geometry"]["rebuilt"])
        self.assertEqual(
            sum(r["neural"]["exact_edit"] for r in edits), report["geometry"]["neural_exact"]
        )

    def test_verification_paths(self):
        def report(proof, changed=True):
            return dict(
                rows=[
                    dict(
                        path="example",
                        edit=dict(status="rebuilt", agreement=proof, changed=changed),
                    )
                ]
            )

        self.assertIn("Exact", h.verify_report(report("pass"), report("pass")))
        self.assertIn("proof changed", h.verify_report(report("pass"), report("identical_brep")))
        with self.assertRaises(ValueError):
            h.verify_report(report("fail"), report("pass"))
        with self.assertRaises(ValueError):
            h.verify_report(report("pass", False), report("pass"))

    def test_rank(self):
        graph = next(cards.cards())["request"]
        original = json.dumps(graph)
        result = h.suggestions(h.load(), "hole diameter", graph)
        self.assertEqual(result["neural"][0]["field"], "f1_diameter")
        for items in result.values():
            self.assertEqual({r["field"] for r in items}, set(graph["parameters"]))
        self.assertEqual(json.dumps(graph), original)
        with self.assertRaisesRegex(ValueError, "Training projects only"):
            h.train([dict(project="JSCAD")])


class Private(unittest.TestCase):
    def test_card_audit(self):
        report = json.loads(h.OUT.with_name("human_cards.json").read_text())
        self.assertEqual(len(report["rows"]), 10)
        seen = set()
        for card, row in zip(cards.cards(), report["rows"], strict=True):
            self.assertEqual(row["design_sha256"], cards.identity(card))
            self.assertTrue(row["original_and_edited_verified"])
            self.assertEqual(set(row["edit_mm"]), set(card["request"]["parameters"]))
            order = intake.keys.order(card["request"])
            self.assertNotIn(order, seen)
            seen.add(order)

    def test_consent(self):
        item = response("test-8", "TestA")
        for k in cards.FLAGS:
            with self.assertRaisesRegex(ValueError, "permission"):
                intake.validate(item | {k: 1}, "test")
        with self.assertRaisesRegex(ValueError, "assigned"):
            intake.validate(item | dict(layout="test-4"), "test")
        with self.assertRaisesRegex(ValueError, "assigned"):
            intake.validate(
                dict(submission=item | dict(split="train"), marked="x", reviewed=True), "train"
            )

    def test_annotations(self):
        for n in range(4, 9):
            item = response(f"train-{n}", "Writer_A")
            _, row = intake.validate(item, "train")
            self.assertIn("f1_x", row["spans"])
        with self.assertRaisesRegex(ValueError, "wording"):
            intake.validate(item | dict(marked=item["marked"] + " changed"), "train")
        with self.assertRaisesRegex(ValueError, "Review"):
            intake.validate(item | dict(reviewed=False), "train")
        with TemporaryDirectory() as folder:
            source = Path(folder) / "raw"
            dest = Path(folder) / "sheet"
            source.write_text(json.dumps(item["submission"]))
            self.assertEqual(intake.sheet(source, dest), row["request"])
            self.assertFalse(json.loads(dest.read_text())["reviewed"])
            with self.assertRaises(FileExistsError):
                intake.sheet(source, dest)

    def test_split(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(intake, "public", return_value=[]),
            patch.object(intake.model12_data, "public_rows", return_value=[]),
        ):
            train, test = Path(folder) / "train", Path(folder) / "test"
            train.write_text(json.dumps(response("train-4", "Writer_A")))
            test.write_text(json.dumps(response("test-8", "writer_a")))
            with self.assertRaisesRegex(ValueError, "crosses"):
                intake.collect([train], [test])
            test.write_text(json.dumps(response("test-8", "writer_b")))
            a, b = intake.collect([train], [test])
            self.assertEqual((len(a), len(b)), (1, 1))
            with patch.object(intake, "public", return_value=a):
                with self.assertRaisesRegex(ValueError, "public wording"):
                    intake.collect([train], [test])

    @unittest.skipUnless(shutil.which("node"), "Node required to check the offline card")
    def test_card(self):
        with patch("cadbench.search4.solid"):
            page = cards.render(next(cards.cards()))
        self.assertIn("private training and evaluation", page)
        self.assertNotIn("{{", page)
        stub = """
        const assert=require('node:assert/strict'),els={},document={
          getElementById:id=>els[id]??={value:'',checked:false,checkValidity(){return true}},
          createElement:()=>({click(){}})
        };
        let result;
        const URL={createObjectURL:b=>{result=b;return 'local'},revokeObjectURL(){}};
        const setTimeout=fn=>fn();
        """
        check = """
        el('author').value='Writer_A';el('text').value='An independent description';
        flags.forEach(id=>el(id).checked=true);
        el('form').onsubmit({preventDefault(){}});
        result.text().then(t=>{const row=JSON.parse(t);assert(row.consent_local_use);assert.equal(row.split,'train')});
        assert(flags.every(id=>!el(id).checked));
        """
        script = page.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "-"], text=True, input=stub + script + check, check=True)

    def test_local_fit(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        train = [intake.validate(response("train-4", "A1"), "train")[1]]
        test = [intake.validate(response("test-4", "B2"), "test")[1]]
        real = intake.model12_train.train

        def tiny(path, size, extra):
            self.assertEqual(set(extra[0]), {"text", "request", "spans"})
            real(path, size=size, extra=extra, epochs=1)

        with (
            TemporaryDirectory() as folder,
            patch.object(intake.model12_data, "public_rows", return_value=[]),
            patch.object(intake.model12_train, "train", tiny),
        ):
            out = Path(folder) / "private"
            report = intake.fit(train, test, out, "small")
            self.assertEqual(report["after"]["refused"], 1)
            _, vocab = intake.model12.load(out / intake.model12.SMALL.name)
            self.assertNotIn("secretword", vocab)
            self.assertNotIn(train[0]["writer"], json.dumps(report))
            self.assertNotIn(test[0]["writer"], json.dumps(report))
