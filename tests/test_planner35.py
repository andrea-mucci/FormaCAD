import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import planner35 as p, train35, stress35


class Planner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "out"
        self.plate = dict(width=60, length=38, thickness=4, diameter=12)
        self.job = dict(plate=self.plate)
        installed = patch.object(p, "installed", return_value=set(p.TOOLS))
        installed.start()
        self.addCleanup(installed.stop)

    def test_coverage_and_latency(self):
        s = p.prepare(dict(**self.job, need=["step", "blend"], seconds={"occt": 0.01}))
        self.assertEqual(p.fixed(s, []), "occt")
        self.assertEqual(p.options(s, ["execution_error"]), ["stop"])
        s["need"] = {"blend"}
        self.assertEqual(p.fixed(s, ["passed"]), "blender")
        self.assertNotIn("accept", p.options(s, ["passed"]))
        self.assertEqual(p.options(s, ["passed", "rejected"]), ["stop"])

    def test_dependencies_and_budget(self):
        s = p.prepare(
            dict(native=dict(parameters={}, features=[]), available=["native", "cadquery"])
        )
        self.assertEqual(p.fixed(s, []), "stop")
        s = p.prepare(dict(**self.job, need=["ocp", "cq", "blend"]))
        self.assertEqual(p.fixed(s, []), "stop")

    def test_inputs(self):
        for plate in (
            dict(self.plate, x_span=60),
            dict(self.plate, diameter=None),
            dict(self.plate, diameter=90),
        ):
            self.assertEqual(p.fixed(p.prepare(dict(plate=plate)), []), "ask")
        for change in (
            dict(need=["shell"]),
            dict(seconds={"occt": float("nan")}),
            dict(script="run"),
        ):
            with self.assertRaises(ValueError):
                p.prepare(self.job | change)
        with self.assertRaises(ValueError):
            json.loads('{"plate":{"width":3,"width":4}}', object_pairs_hook=p.unique)

    def test_unavailable_never_runs(self):
        model = p.Policy()
        with patch.object(p.t, "attempt", side_effect=AssertionError):
            out = p.execute(model, dict(**self.job, available=[]), self.root)
        self.assertIsNone(out["accepted"])
        self.assertEqual(out["steps"][0]["action"], "stop")
        with self.assertRaises(FileExistsError):
            p.execute(model, self.job, self.root)

    @staticmethod
    def passed(tool, proposal, target, root, index):
        return dict(
            status="passed", inspection=dict(ok=True, errors=[]), directory=f"attempt-{index}"
        )

    def test_exact_editable_arguments_override_mesh_tolerance(self):
        job = dict(**self.job, draft=dict(self.plate, diameter=12.00001))
        with patch.object(p.t, "attempt", side_effect=self.passed) as call:
            r = p.execute(None, job, self.root)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args.args[1], self.plate)
        self.assertEqual(r["steps"][0]["event"]["status"], "rejected")
        self.assertEqual(r["accepted"], ["attempt-2"])

    def test_partial_bundle_is_withheld(self):
        job = dict(**self.job, need=["blend", "step"])

        def attempt(*args):
            return self.passed(*args) if args[-1] == 1 else dict(status="execution_error")

        with patch.object(p.t, "attempt", side_effect=attempt):
            r = p.execute(None, job, self.root)
        self.assertIsNone(r["accepted"])
        self.assertEqual(r["steps"][-1]["action"], "stop")

    def test_fallback_and_contradictory_report(self):
        with patch.object(p.t, "attempt", side_effect=self.passed):
            r = p.execute(None, self.job, self.root, fault="outage")
        self.assertEqual([s["action"] for s in r["steps"]], ["freecad", "occt", "accept"])
        with patch.object(
            p.t, "attempt", return_value=dict(status="passed", inspection=dict(ok=False, errors=[]))
        ):
            with self.assertRaises(ValueError):
                p.execute(None, self.job, self.root.parent / "bad")

    def test_bad_pointer_stops_and_nonfinite_checkpoint_fails(self):
        model = p.Policy()
        with (
            patch.object(p, "choose", return_value=dict(raw="freecad", action="freecad")),
            patch.object(model, "copy", return_value={}),
            patch.object(p.t, "attempt", side_effect=AssertionError),
        ):
            r = p.execute(model, self.job, self.root)
        self.assertIsNone(r["accepted"])
        self.assertEqual(r["steps"][0]["reason"], "argument mismatch")
        with torch.no_grad():
            model.pointer.weight.fill_(float("nan"))
        path = self.root / "bad.pt"
        torch.save(dict(schema=p.VERSION, state=model.state_dict()), path)
        with self.assertRaises(ValueError):
            p.load(path)

    def test_reproducibility_and_split(self):
        self.assertEqual(list(train35.simulated(20)), list(train35.simulated(20)))
        for split in ("train", "test"):
            for job in train35.jobs(split, 100):
                s = p.prepare(job)
                if not s["issue"]:
                    self.assertEqual(s["target"]["thickness"] < 2, split == "test")

    def test_separate_provenance(self):
        self.root.mkdir()
        rows = list(train35.simulated(50))
        data = train35.write_tables(self.root, rows)
        features = list(map(json.loads, data.read_text().splitlines()))
        groups = list(map(json.loads, (self.root / "groups.jsonl").read_text().splitlines()))
        self.assertEqual(len({r["trajectory"] for r in groups}), 50)
        for i, (example, meta) in enumerate(zip(features, groups, strict=True)):
            self.assertEqual(set(example), {"x", "label", "source"})
            self.assertEqual(meta["split"], "train")
            self.assertEqual(meta["row"], i)
            self.assertEqual(meta["sha256"], train35.fingerprint(example))

    def test_independent_bundle_search(self):
        needs = {"fcstd", "blend"}
        active = {"freecad", "blender", "openscad"}
        self.assertEqual(stress35.feasible(needs, active, 1), [])
        self.assertEqual(stress35.feasible(needs, active, 2), [("blender", "freecad")])

    def test_training_roundtrip(self):
        rows = list(train35.simulated(100))
        model = train35.train(rows, 35, epochs=2)
        torch.save(dict(schema=p.VERSION, state=model.state_dict()), self.root)
        loaded = p.load(self.root)
        s = p.prepare(self.job)
        self.assertEqual(p.choose(model, s, []), p.choose(loaded, s, []))
        self.assertEqual(model.copy(self.plate), loaded.copy(self.plate))
