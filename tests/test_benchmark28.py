import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cadquery as cq
import numpy as np

from cadbench import benchmark28 as bench, generate28, grid28, organic28, tunnels28


class Evaluation(unittest.TestCase):
    def test_sparse_child_order_and_unselected_parents(self):
        prob = np.full((3,) * 3, 0.25)
        child = np.arange(8).reshape(1, 2, 2, 2) / 8
        ids = np.array([np.ravel_multi_index((2, 0, 1), prob.shape)])
        filled = grid28.materialize(prob, ids, child)
        np.testing.assert_array_equal(filled[4:6, :2, 2:4], child[0])
        self.assertTrue((filled[:4] == 0.25).all())
        with self.assertRaises(ValueError):
            grid28.materialize(prob, ids.repeat(2), child.repeat(2, axis=0))

    def test_losses_are_counted_even_if_average_improves(self):
        a = dict(iou=0.8, sections=8, same_genus=True)
        b = dict(iou=0.95, sections=7, same_genus=False)
        rows = [
            dict(choice="curved", warning=True, scores=dict(previous=a, selected=b)),
            dict(choice=None, warning=True, scores={}),
        ]
        summary = bench.summarize(rows)
        self.assertEqual(summary["paired"]["lost_genus"], 1)
        self.assertEqual(summary["methods"]["selected"]["mean_all"], 0.475)
        self.assertEqual(summary["methods"]["selected"]["exact_profiles"], 0)
        self.assertIsNone(summary["methods"]["overlap_only"]["mean_valid"])

    def test_replay_and_modified_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            (root / "base/decision.json").write_text('{"candidate":null,"genus":{}}')
            (root / "fine").mkdir()
            (root / "fine/recipe.json").write_text("{}")
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(root / "fine/part.step"))
            decision = dict(previous=None, candidate="fine", genus={"fine": 0})
            (root / "decision.json").write_text(json.dumps(decision))
            _, meshes = generate28.replay(root, root / "copy")
            self.assertIn("fine", meshes)
            decision["genus"]["fine"] = 1
            (root / "decision.json").write_text(json.dumps(decision))
            with self.assertRaisesRegex(ValueError, "topology"):
                generate28.replay(root, root / "changed")

    def test_small_valid_fragment_requires_more_observations(self):
        from cadbench import review28

        _, arrays = organic28.sample(organic28.design(0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = review28.selected(root, "fine")
            path.parent.mkdir(parents=True)
            cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(path))
            report = review28.audit(arrays, root, "fine")
            self.assertGreater(report["outside_fraction"], 0.5)
            self.assertEqual(report["action"], "request_more_observations")
            with self.assertRaises(ValueError):
                review28.selected(root, "../other")
            self.assertEqual(
                review28.audit(arrays, root, None)["action"], "request_more_observations"
            )

    def test_paired_resampling_keeps_failures_and_rejects_repeated_projects(self):
        from cadbench import paired28

        score = dict(iou=0.75, sections=8, same_genus=True)
        rows = [
            dict(project="a", scores=dict(previous=score, selected=score)),
            dict(project="b", scores=dict(selected=score)),
            dict(project="c", scores={}),
        ]
        result = paired28.compare(rows, 500)
        self.assertEqual(result, paired28.compare(rows, 500))
        self.assertEqual(result["metrics"]["iou"]["change"], 0.25)
        self.assertEqual(result["metrics"]["same_genus"]["wins"], 1)
        self.assertEqual(result["metrics"]["returned"]["ties"], 2)
        with self.assertRaises(ValueError):
            paired28.compare(rows + rows)

    def test_resume_checks_every_file(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(grid28, "source", return_value=("fixture", None)),
        ):
            root = Path(tmp)
            (root / "score.json").write_text('{"project":"fixture"}')
            (root / "recipe.json").write_text("{}")
            (root / "complete.json").write_text(
                json.dumps(dict(baseline=None, files=bench.inventory(root)))
            )
            job = (None, None, root, (), None, 1, 1)
            self.assertEqual(bench.worker(job)["project"], "fixture")
            (root / "recipe.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed completed"):
                bench.worker(job)


class Procedural(unittest.TestCase):
    def test_blind_floors_and_three_open_channels(self):
        r = dict(organic28.design(2), bend=0.0, twist=0.0, waist=0.0, bore_fraction=0.23)
        keys = []
        for g in range(4):
            meta, arrays = organic28.sample(dict(r, through=g))
            keys.append(meta["normalized_sha256"])
            x = tunnels28.features(arrays)
            self.assertEqual(x.shape, (6, 64, 64))
            self.assertEqual(tunnels28.projected(x), g)
        self.assertEqual(len(set(keys)), 4)
        with self.assertRaises(ValueError):
            organic28.mesh(dict(r, through=4))

    def test_edited_stl_round_trip(self):
        from cadbench.organic16_mesh import read_mesh

        r = dict(organic28.design(1), through=2, height_mm=74.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edited.stl"
            organic28.export(r, path)
            np.testing.assert_array_equal(read_mesh(path.read_bytes(), ".stl"), organic28.mesh(r))
            with self.assertRaises(FileExistsError):
                organic28.export(r, path)

    def test_extend_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            organic28.build(root, 1)
            organic28.build(root, 2)
            self.assertEqual(len((root / "index.jsonl").read_text().splitlines()), 2)
            with self.assertRaises(ValueError):
                organic28.build(root, 1)
            (root / "shape-000000/observations.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "payload"):
                organic28.build(root, 2)
