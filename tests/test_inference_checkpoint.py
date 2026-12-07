from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from formacad.models import checkpoint


class Checkpoint(unittest.TestCase):
    def test_exact_binding_no_implicit_conversion(self):
        def factory():
            return torch.nn.Linear(2, 1)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.pt"
            original = factory()
            state = original.state_dict()
            torch.save(dict(weights=state, seed=1), path)
            restored, meta = checkpoint.restore(path, factory, seed=1)
            self.assertFalse(restored.training)
            self.assertEqual(meta, dict(seed=1))
            self.assertTrue(torch.equal(original.weight, restored.weight))
            with self.assertRaises(ValueError):
                checkpoint.restore(path, factory, seed=True)
            for bad in (
                {},
                dict(state, extra=state["bias"]),
                dict(state, bias=torch.ones(1, 1)),
                dict(state, bias=torch.zeros(1, dtype=torch.float64)),
                dict(state, bias=torch.tensor([float("nan")])),
                dict(state, bias=None),
            ):
                torch.save(dict(weights=bad), path)
                with self.assertRaises(ValueError):
                    checkpoint.restore(path, factory)
