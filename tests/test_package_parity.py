"""Synthetic frozen outputs obtained before migration at 71b71f2 on CPU."""

import importlib
import json
import types
import unittest

import numpy as np
import torch

from formacad.data import fluted
from formacad.models import feedback_encoder, metric_encoder
from formacad.solvers import fluted_fit

GOLDEN = json.loads(
    '{"review": {"recipe": {"schema": "formacad.fluted28.v1", "channels": 3, "through": 2, "lobes": 7, "radius_mm": 34.61076205968857, "height_mm": 55.731615364551544, "bore_fraction": 0.18994004666805267, "floor_fraction": 0.139972984790802, "flute": 0.08548262715339662, "twist": 0.09707098007202153, "waist": 0.003813518285751355, "bend": 0.052687022686004614, "aspect": 0.997971396446228}, "intent": null, "section_conflict": true, "section_counts": [2, 0], "state_probabilities": [0.09314292669296265, 0.15601100027561188, 0.1544913351535797, 0.12418338656425476, 0.07053155452013016, 0.11301323771476746, 0.03611866012215614, 0.18674440681934357, 0.0657634362578392], "status": "ask", "proposed_through": null}, "means": [0.5439198613166809, 0.5672848224639893], "recipe": {"schema": "formacad.fluted28.v1", "height_mm": 83.99690862903714, "radius_mm": 42.66281461077377, "aspect": 1.1262230768463168, "bend": 0.03861764485204357, "waist": 0.09492233011465355, "flute": 0.029637443701412646, "twist": 0.3349960286679441, "lobes": 3, "floor_fraction": 0.2072911136170026, "channels": 1, "through": 1, "bore_fraction": 0.19370940636961187}, "questions": []}\n'
)


class PackageParity(unittest.TestCase):
    def test_fixed_seed(self):
        from cadbench import organic28, shared42, precision42, shared40

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

        def run(model, parent, solver, design):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(4301)
                net = model.Shared(parent.Shared("large"), "feedback").eval()
                obs = model.capture(54321, True)
                review, maps = model.infer(net, obs, "open every channel")
                recipe, fit = solver.refine(obs, design.design(123))
                return dict(
                    review=review,
                    means=maps.mean((1, 2)).tolist(),
                    recipe=recipe,
                    questions=fit["questions"],
                ), maps

        old, before = run(shared42, shared40, precision42, organic28)
        new, after = run(feedback_encoder, metric_encoder, fluted_fit, fluted)
        self.assertEqual(old, new)
        np.testing.assert_array_equal(before, after)

        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    compare(a[k], b[k])
            elif isinstance(a, list):
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            elif isinstance(a, float):
                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)
            else:
                self.assertEqual(a, b)

        compare(GOLDEN, new)

    def test_imports(self):
        from formacad._modules import MOVED

        for old, new in MOVED.items():
            with self.subTest(module=old):
                module = importlib.import_module(new)
                self.assertIs(importlib.import_module("cadbench." + old), module)
                self.assertFalse(
                    [
                        name
                        for name, value in vars(module).items()
                        if len(name) == 1 and isinstance(value, types.ModuleType)
                    ]
                )
