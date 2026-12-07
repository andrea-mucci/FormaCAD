import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from formacad.data import programs
from formacad.kernel import program as kernel
from archive.program55 import program
from archive.program55 import train_program


class ProgramDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = [["box", 80, 60, 30], ["blind", "top", 0, 0, 19, 9], ["move", 5, 4, 3]]
        cls.views = programs.capture(kernel.triangles(cls.code), 58, 0.1)

    def test_inputs_are_six_view_only_and_keep_exact_external_values(self):
        exact = 12.345678901234
        pixels, bank, hints, local = program._input(self.views, "slot", [exact])
        self.assertEqual((pixels.shape, local.shape), ((6, 64, 64), (8, 28)))
        self.assertEqual(bank[-8], exact)
        self.assertNotEqual(float(np.float32(exact)), exact)
        self.assertEqual(np.count_nonzero(hints), 4)
        np.testing.assert_equal(
            program.measure(dict(self.views, program="ignored")), program.measure(self.views)
        )
        for request, values in (("a" * 49, []), ("", [float("nan")]), ("", [0] * 9)):
            with self.assertRaises(ValueError):
                program._input(self.views, request, values)
        with self.assertRaises(ValueError):
            program.measure({k: v for k, v in self.views.items() if not k.startswith("negative_")})

    def test_joint_gradients_copy_only_and_restricted_reload(self):
        torch.manual_seed(77)
        model = program.Program()
        self.assertTrue(5_000_000 <= sum(p.numel() for p in model.parameters()) <= 20_000_000)
        sample = train_program.encode(self.code, self.views, 0)
        batch = [torch.tensor(np.stack([array, array])) for array in sample]
        objective = program.loss(model, *batch)
        self.assertTrue(torch.isfinite(objective))
        objective.backward()
        for weight in (
            model.image[1].weight,
            model.cut_type.weight,
            model.keys.weight,
            model.encoder.layers[0].linear1.weight,
            model.decoder.layers[-1].linear2.weight,
        ):
            self.assertGreater(float(weight.grad.abs().sum()), 0)
        bank = program.measure(self.views)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            record = dict(
                version=program.VERSION, operations=list(program.OPS), weights=model.state_dict()
            )
            torch.save(record, path)
            copy = program.load(path)
            code = program.predict(copy, self.views)
            self.assertEqual(code, program.predict(model.eval(), self.views))
            for op, *args in code:
                for field, value in zip(kernel.SPEC[op], args, strict=True):
                    if field not in ("count", "face"):
                        self.assertIn(value, bank)
            torch.save(dict(record, version="wrong"), path)
            with self.assertRaises(ValueError):
                program.load(path)

    def test_copy_bypasses_float32_and_bounded_decoder_fails_explicitly(self):
        exact = 12.345678901234
        _, bank, _, _ = program._input(self.views, measurements=[exact])
        labels = program._targets(self.code, bank)
        op = np.eye(len(program.OPS))[labels[:, 0]]
        face = np.zeros((len(op), len(program.FACES)))
        count = np.zeros((len(op), program.COUNT))
        points = np.zeros((len(op), program.ARGS, len(bank)))
        points[:, :, -8] = 1
        rows = program.decode((op, face, count, points), bank)
        self.assertEqual(rows[0], ["box", exact, exact, exact])
        with self.assertRaises(ValueError):
            program._targets([self.code[0], *[self.code[1]] * 4, self.code[-1]], bank)

    def test_cache_rejects_reserved_pair_and_changed_source(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            cache = Path(directory) / "cache"
            cache.mkdir()

            def write(rows):
                np.savez(
                    path,
                    program=[json.dumps(rows)],
                    **{k: np.stack([v]) for k, v in self.views.items()},
                )

            write([self.code[0], ["countersink", "top", 0, 0, 8, 0, 15, 3], self.code[-1]])
            with self.assertRaisesRegex(ValueError, "reserved"):
                train_program.cache_shard(path, cache, 0)
            write(self.code)
            first = train_program.cache_shard(path, cache, 0)
            self.assertEqual(first, train_program.cache_shard(path, cache, 0))
            write(self.code[:1] + self.code[-1:])
            with self.assertRaisesRegex(ValueError, "stale"):
                train_program.cache_shard(path, cache, 0)
