import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cadbench import benchmark34, decisions34, native34, review34, sandbox34, tools34

GOAL = dict(width=45, length=30, thickness=5, diameter=10)
LINUX = bool(shutil.which("bwrap") and sys.prefix != sys.base_prefix)


class Workflow(unittest.TestCase):
    def test_contract(self):
        for change in [
            dict(script="run"),
            dict(width=True),
            dict(length=float("nan")),
            dict(diameter=30),
            dict(thickness=-1),
            dict(width="2"),
        ]:
            with self.assertRaises(ValueError):
                tools34.dimensions(GOAL | change)
        with self.assertRaises(ValueError):
            native34.execute(dict(pending=["which bore?"], request={}), Path("."))
        with self.assertRaises(ValueError):
            tools34.run("shell", GOAL, Path("."))

    def test_unavailable_is_terminal(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sandbox34, "launch", side_effect=OSError("blocked")),
        ):
            out = Path(tmp) / "result"
            trace = tools34.run("occt", GOAL, out, proposal=dict(GOAL, diameter=0))
            self.assertIsNone(trace["accepted"])
            self.assertEqual(len(trace["attempts"]), 1)
            self.assertEqual(trace["attempts"][0]["action"], "stop_for_review")
            with self.assertRaises(FileExistsError):
                tools34.run("occt", GOAL, out)

    def test_review(self):
        options = dict(original=dict(tunnels=1), extended=dict(tunnels=0))
        self.assertEqual(review34.choose(options), (None, "confirm_tunnel_count"))
        self.assertEqual(review34.choose(options, 1)[0], "original")
        self.assertEqual(review34.choose(options, 0)[0], "extended")
        self.assertIsNone(review34.choose(options, 2)[0])
        self.assertEqual(
            review34.choose(dict(original=None, extended=dict(tunnels=0)))[0], "extended"
        )
        with self.assertRaises(ValueError):
            review34.choose(options, True)

    def test_training_separation(self):
        held = {g["width"] for _, g, _ in benchmark34.cases()}
        train = list(benchmark34.train_cases(30, 34))
        self.assertEqual(train, list(benchmark34.train_cases(30, 34)))
        self.assertFalse(held.intersection(g["width"] for _, g, _ in train))

    @unittest.skipUnless(LINUX, "Linux bubblewrap and virtual environment required")
    def test_isolation_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, FORMACAD_SECRET="hidden"):
            p = Path(tmp)
            work = p / "work"
            work.mkdir()
            (p / "private").write_text("private")
            probe = """import os,pathlib,socket
assert 'FORMACAD_SECRET' not in os.environ
assert not pathlib.Path('../private').exists()
assert not pathlib.Path('/dev/nvidia0').exists()
assert not any(name!='lo' for _,name in socket.if_nameindex())
try: pathlib.Path('forbidden').touch()
except OSError: pass
else: raise RuntimeError('read-only mount writable')
"""
            sandbox34.launch([sys.executable, "-I", "-c", probe], work, p / "log", readonly=True)
            with self.assertRaises(subprocess.TimeoutExpired):
                sandbox34.launch(["/usr/bin/sleep", "10"], work, p / "slow", timeout=0.2)

    @unittest.skipUnless(LINUX, "Linux bubblewrap and virtual environment required")
    def test_real_repair_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "result"
            trace = tools34.run("occt", GOAL, root, proposal=dict(GOAL, diameter=0))
            self.assertEqual(trace["accepted"], "attempt-2", trace)
            self.assertEqual(json.loads((root / "trace.json").read_text()), trace)
            first, second = benchmark34.examples(trace)
            self.assertEqual(first["input"]["history"], [])
            self.assertIn("STL tunnel count", first["label"]["observation"]["inspection"]["errors"])
            self.assertEqual(
                second["input"]["history"][0]["observation"], first["label"]["observation"]
            )
            self.assertEqual(second["label"]["action"], "accept")
            self.assertNotIn("artifacts", json.dumps([first, second]))
            proposal = dict(GOAL, diameter=0)
            checked = decisions34.verified(root, "occt", GOAL, proposal)
            repair, accept = decisions34.decisions(checked)
            self.assertEqual(repair["label"]["next_call"], second["input"]["call"])
            self.assertIsNone(accept["label"]["next_call"])
            self.assertEqual(repair["design_group"], accept["design_group"])
            (root / "attempt-1/part.stl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                decisions34.verified(root, "occt", GOAL, proposal)

    @unittest.skipUnless(LINUX and Path("/snap/freecad/current").exists(), "FreeCAD Snap required")
    def test_reviewed_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = json.loads(
                (sandbox34.ROOT / "results/gen10/conversation/native/request.json").read_text()
            )
            result = native34.execute(request, Path(tmp) / "native")
            self.assertTrue(result["accepted"], result)
            self.assertEqual(len(result["attempts"][0]["inspection"]["checks"]), 4)
            request["features"][0]["kind"] = "unknown"
            invalid = native34.execute(request, Path(tmp) / "invalid")
            self.assertIsNone(invalid["accepted"])
