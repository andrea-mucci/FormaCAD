import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import benchmark30, field29, generate30, sweeps29, tube30, tube30_step


class TubeTests(unittest.TestCase):
    def test_training_and_shifted_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.pt"
            result = tube30.train(path, 16)
            self.assertEqual(result["training"], 16)
            model = tube30.load(path)
            self.assertEqual(model(torch.zeros(6, 18)).shape, (6, 4))
            self.assertFalse(model.training)

    def test_translated_mesh_and_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tri = sweeps29.mesh(sweeps29.recipe(0, True)) + [42, -21, 8]
            field29.write_stl(root / "input.stl", tri)
            obs = generate30.observations(root / "input.stl")
            output = root / "result"
            report = generate30.generate(obs, None, output)
            self.assertEqual(report["tunnels"], 1)
            recipe = json.loads((output / "recipe.json").read_text())
            np.testing.assert_allclose(recipe["center_mm"], [42, -21, 8], atol=0.2)
            first = tube30_step.build(recipe)
            recipe["thickness_ratio"] *= 1.1
            edited = tube30_step.export(recipe, root / "edited.step")
            self.assertAlmostEqual(edited.Volume() / first.Volume(), 1.21, places=2)
            with self.assertRaises(ValueError):
                generate30.generate(obs, None, output)

    def test_arc_and_bad_dimensions(self):
        r = dict(sweeps29.recipe(1, True), schema=tube30.SCHEMA, center_mm=[0, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreater(tube30_step.export(r, Path(tmp) / "arc.step").Volume(), 0)
        with self.assertRaises(ValueError):
            tube30_step.build(dict(r, aspect=-1))

    def test_abstention_and_incumbent(self):
        obs = dict(points_mm=np.zeros((300, 3)), normals=np.ones((300, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "abstain"
            self.assertIsNone(generate30.generate(obs, None, folder)["candidate"])
            self.assertFalse((folder / "part.step").exists())

            def previous(arrays, weights, stage, **kwargs):
                stage.mkdir()
                return dict(candidate="fit-torus")

            with (
                patch.object(generate30.generate29, "generate", previous),
                patch.object(generate30, "recover") as recover,
            ):
                self.assertEqual(
                    generate30.generate(obs, None, Path(tmp) / "keep", weights=())["candidate"],
                    "fit-torus",
                )
                recover.assert_not_called()

    def test_preview_is_optional_and_screened(self):
        from cadbench import field28, field29, observations23, repair29, topo30

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            obs = dict(points_mm=np.ones((3, 3)), normals=np.ones((3, 3)))
            with (
                patch.object(topo30, "load"),
                patch.object(field28, "load"),
                patch.object(observations23, "frame", return_value=(np.zeros(3), np.ones(3))),
                patch.object(topo30, "predict", return_value=(None, {})),
                patch.object(field29, "surface", return_value=np.ones((3, 3, 3))),
                patch.object(repair29, "support", return_value=dict(accepted=False)),
                patch.object(field29, "write_stl") as write,
            ):
                result = generate30.ranked_preview(obs, None, None, folder)
                self.assertFalse(result["exported"])
                write.assert_not_called()
            with self.assertRaises(ValueError):
                generate30.generate(obs, None, folder / "result", ranker=folder / "model")

    def test_denominator_and_seam(self):
        s = benchmark30.summary([None, dict(iou=0.8, correct=1)])
        self.assertEqual(s["mean_all"], 0.4)
        self.assertEqual(s["mean_returned"], 0.8)
        _, extent = tube30.gap(np.linspace(5, 8, 100))
        self.assertAlmostEqual(extent, 3)
