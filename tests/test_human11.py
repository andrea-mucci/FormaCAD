"""Synthetic fixtures only. The released record stores source locations and hashes."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadbench import example9, human11 as h, human11_data as d, human11_followup as private


class Historical(unittest.TestCase):
    def test_checked_declarations(self):
        py = '''class Plate:
    """Description.

    Args:
        length (float): overall length
        stale (float): retired field
        depth (float): total depth
    """
    def __init__(self, length, depth): pass
'''
        rows = list(d.groups("build123d/example.py", py))
        self.assertEqual([(r["line"], r["key"]) for r in rows], [(5, "length"), (7, "depth")])
        scad = """// Module: plate()
// Arguments:
//   l = overall length
//   stale = retired field
//   d = total depth
module plate(l=12,d=8) {}
"""
        rows = list(d.groups("BOSL2/example.scad", scad))
        self.assertEqual([r["choices"] for r in rows], [["d", "l"]] * 2)
        self.assertFalse(
            list(d.groups("BOSL2/example.scad", scad.replace("module plate", "module other")))
        )

    def test_hash_and_split(self):
        files = {
            "cadquery/sample.py": "a=1 # Overall Length!\nb=2 # overall depth\nraise Exception()\n",
            "BOSL2/a.scad": "// Module: p()\n// Arguments:\n//   a = overall length\n//   b = thickness\nmodule p(a,b){}\n",
        }
        files["BOSL2/b.scad"] = files["BOSL2/a.scad"]
        rows = d.split(files)
        self.assertEqual([r["text"] for r in rows if r["project"] in d.TRAIN], ["thickness"])
        with self.assertRaises(ValueError):
            h.train(rows)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cadquery/sample.py"
            path.parent.mkdir()
            path.write_text(files["cadquery/sample.py"])
            with self.assertRaises(ValueError):
                d.fetch("cadquery/sample.py", "bad", Path(folder))

    def test_mask_and_suggestions(self):
        self.assertEqual(h.mask("Bolt diameter at the TopEdge", ["dia", "top_edge"]), "bolt at the")
        q = example9.target()
        result = h.suggestions(h.load(), "diameter of the hole", q)
        self.assertEqual(result["neural"][0]["field"], "f1_diameter")
        for scores in result.values():
            self.assertEqual(set(r["field"] for r in scores), set(q["parameters"]))
            self.assertNotIn("f3_diameter", [r["field"] for r in scores])

    def test_native_edit_is_scored_against_literal(self):
        path = "cadquery/block.py"
        source = "import cadquery as cq\nx=14.0 # length\ny=9.0 # width\nresult=cq.Workplane('XY').box(x,y,3)\n"
        rows = list(d.groups(path, source))
        for row in rows:
            row["full"] = {"first": {"field": "x"}}
        totals = h.geometry({path: source}, rows)
        self.assertEqual(totals, {"rebuilt": 2, "changed": 2, "first_exact": 1})
        self.assertFalse(rows[1]["edit"]["first"]["same_shape"])

    def test_public_record(self):
        report = json.loads(h.OUT.read_text())
        self.assertEqual(report["weights_sha256"], sha256(h.WEIGHTS.read_bytes()).hexdigest())
        self.assertEqual(report["pins_sha256"], sha256(d.PINS.read_bytes()).hexdigest())
        self.assertEqual(report["counts"], Counter(r["project"] for r in report["rows"]))
        self.assertEqual(report["parameters"], sum(p.numel() for p in h.load().parameters()))
        self.assertTrue(all("text" not in r and r["key"] in r["choices"] for r in report["rows"]))
        for project in d.TEST:
            rows = [r for r in report["rows"] if r["project"] == project]
            for mode, methods in report["evaluation"][project].items():
                for method, stats in methods.items():
                    self.assertEqual(stats["n"], len(rows))
                    self.assertEqual(
                        stats["correct"], sum(r[mode][method]["field"] == r["key"] for r in rows)
                    )
                    self.assertEqual(
                        stats["unique_correct"],
                        sum(
                            r[mode][method]["correct"] and not r[mode][method]["tied"] for r in rows
                        ),
                    )
        trials = [r["edit"] for r in report["rows"] if r.get("edit", {}).get("status") == "rebuilt"]
        self.assertEqual(len(trials), report["geometry"]["rebuilt"])
        for method in report["evaluation"]["cadquery"]["full"]:
            self.assertEqual(
                sum(r[method]["exact_edit"] for r in trials), report["geometry"][method + "_exact"]
            )

    def test_private_followups(self):
        fixture = dict(
            study="followup10-v1",
            writer="C33",
            private_evaluation=True,
            answers=dict(
                position="Decrease it by 5 mm",
                size="Set its diameter to 9.5 mm",
                midpoint="Link window x to halfway between hole x and boss x",
            ),
        )
        with self.assertRaises(ValueError):
            private.score([fixture | dict(private_evaluation=False)])
        result = private.score([fixture])
        self.assertEqual(result["transitions"], {"exact_to_exact": 3})
        self.assertNotIn("C33", json.dumps(result))
        self.assertNotIn("Decrease", json.dumps(result))
