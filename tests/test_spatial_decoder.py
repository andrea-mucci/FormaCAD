"""The v1 copy-only contract remains independently tested against archive/program55."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import torch

from formacad.data import programs
from formacad.kernel import program as kernel
from formacad.models import program
from scripts import train_program


def tensor_batch(code, views):
    return [torch.as_tensor(v)[None] for v in train_program.encode(code, views, 0)]


class SpatialDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = [["box", 80, 60, 30], ["blind", "right", 2, 3, 19, 9], ["move", 5, 4, 3]]
        tri = kernel.triangles(cls.code)
        cls.views = {n: programs.capture(tri, 58, 0.1, resolution=n) for n in (64, 128)}

    def test_independent_camera_tokens_and_resolution(self):
        model = program.Program().eval()
        self.assertTrue(5_000_000 <= sum(p.numel() for p in model.parameters()) <= 5_722_896)
        for size, obs in self.views.items():
            pixels, bank, _, anchors, _ = tensor_batch(self.code, obs)
            original = model.images(pixels, bank, anchors)
            self.assertEqual(original.shape, (1, 384, program.WIDTH))
            altered = pixels.clone()
            altered[:, 0] = 0
            changed = model.images(altered, bank, anchors)
            torch.testing.assert_close(original[:, 64:], changed[:, 64:])
            self.assertFalse(torch.equal(original[:, :64], changed[:, :64]))
            with self.assertRaises(ValueError):
                program.Program(resolution=192 - size).images(pixels, bank, anchors)
            with self.assertRaises(ValueError):
                program._input(obs, "x" * 49)
            with self.assertRaises(ValueError):
                program._input(obs, measurements=[np.inf])
            with self.assertRaises(ValueError):
                program._input(obs, measurements=[1.0] * 9)
            with self.assertRaises(ValueError):
                program._input(
                    {key: v for key, v in obs.items() if not key.startswith("negative_")}
                )
            np.testing.assert_equal(
                program.measure(dict(obs, program="ignored")), program.measure(obs)
            )

    def test_visual_kind_gradient_matched_loss_and_reload(self):
        torch.manual_seed(77)
        model = program.Program().eval()
        obs = self.views[128]
        other = [["through", "bottom", -14, 7, 8], ["linear", 3, 4, 0]]
        code = [*self.code[:-1], *other, self.code[-1]]
        batch = tensor_batch(code, obs)
        pixels = batch[0].float().requires_grad_()
        logits = model(pixels, *batch[1:-1])[0]
        image_gradient = torch.autograd.grad(
            logits[0, program.CUT.start, program.OPS.index("blind")], pixels
        )[0]
        self.assertTrue(torch.isfinite(image_gradient).all())
        self.assertGreater(float(image_gradient.abs().sum()), 0)
        objective = program.loss(model, *batch)
        self.assertTrue(torch.isfinite(objective))
        reordered = [code[0], *other, *self.code[1:]]
        torch.testing.assert_close(objective, program.loss(model, *tensor_batch(reordered, obs)))
        objective.backward()
        for weight in (
            model.image[1].weight,
            model.center[-1].weight,
            model.keys.weight,
            model.operation.weight,
            model.regression[-1].weight,
            model.view,
            model.encoder.layers[0].linear1.weight,
            model.decoder.layers[-1].linear2.weight,
        ):
            self.assertGreater(float(weight.grad.abs().sum()), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            record = dict(
                version=program.VERSION, operations=list(program.OPS), weights=model.state_dict()
            )
            torch.save(record, path)
            copy = program.load(path)
            for views in self.views.values():
                self.assertEqual(program.predict(copy, views), program.predict(model, views))
            torch.save(dict(record, version="wrong"), path)
            with self.assertRaises(ValueError):
                program.load(path)

    def test_full_capacity_and_exact_copy_vs_pixel_regression(self):
        exact = 12.345678901234
        _, bank, hints, _ = program._input(self.views[128], "slot", [exact])
        self.assertEqual(np.count_nonzero(hints), 4)
        self.assertNotEqual(float(np.float32(exact)), exact)
        code = [["box", exact, 60, 30], ["chamfer", "top", 1.1], ["fillet", "bottom", 2.1]]
        for i in range(8):
            code.extend([["blind", program.FACES[i % 6], i + 0.123, -5, 7, 4], ["linear", 2, 3, 4]])
        code.append(["move", 5, 4, 3])
        labels = program._targets(code, bank)

        def onehot(column, size):
            return np.eye(size)[np.maximum(column.astype(int), 0)]

        ops = onehot(labels[:, 0], len(program.OPS))
        faces = onehot(labels[:, 1], len(program.FACES))
        counts = onehot(labels[:, 2], program.COUNT)
        points = onehot(labels[:, 3 : 3 + program.ARGS], program.TOKENS + 1)
        rows = program.decode((ops, faces, counts, points, labels[:, 3 + program.ARGS :]), bank)
        kernel.validate(rows)
        self.assertEqual(rows[0][1], exact)
        self.assertEqual(rows[0][2:4], list(bank[2:4]))
        self.assertEqual(len(rows), len(code))
        for expected, actual in zip(code[1:-1], rows[1:-1], strict=True):
            self.assertEqual(expected[:2], actual[:2])
            np.testing.assert_allclose(expected[2:], actual[2:], rtol=1e-6)
        self.assertNotIn(rows[3][2], bank)
        with self.assertRaises(ValueError):
            program._targets([*code[:-1], self.code[1], code[-1]], bank)

    def test_cache_and_restart_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            cache = path.parent / "cache"
            cache.mkdir()

            def write(code):
                np.savez(
                    path,
                    program=[json.dumps(code)],
                    **{k: np.stack([v]) for k, v in self.views[128].items()},
                )

            for extra in (
                [["countersink", "top", 0, 0, 8, 0, 15, 3]],
                [["circular", 5]],
                [["pocket", "top", 2, 3, 5, 6, 7], ["through", "bottom", 2, 3, 4]],
            ):
                write([*self.code[:-1], *extra, self.code[-1]])
                with self.assertRaisesRegex(ValueError, "reserved"):
                    train_program.cache_shard(path, cache, 0)
            write(self.code)
            first = train_program.cache_shard(path, cache, 0)
            self.assertEqual(first, train_program.cache_shard(path, cache, 0))
            for got, want in zip(
                train_program.read([(cache / path.name, "")], 1),
                tensor_batch(self.code, self.views[128]),
                strict=True,
            ):
                torch.testing.assert_close(got, want, equal_nan=True)
            write(self.code[:1] + self.code[-1:])
            with self.assertRaisesRegex(ValueError, "stale"):
                train_program.cache_shard(path, cache, 0)
            clock = cache / "clock"
            train_program.Budget(clock, 100).check(time.perf_counter())
            resumed = train_program.Budget(clock, 100)
            self.assertGreaterEqual(resumed.used, 60)
            with self.assertRaisesRegex(ValueError, "exhausted"):
                resumed.check(time.perf_counter() - 45)
