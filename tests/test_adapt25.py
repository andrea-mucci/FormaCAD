import unittest
import torch
from cadbench import adapt25, adaptive25


class Adaptation(unittest.TestCase):
    def test_only_attention_changes(self):
        torch.manual_seed(42)
        model = adaptive25.Model().eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        batch = torch.rand(3, 2, 8, 18), torch.zeros((3, 8, 2), dtype=torch.long)
        adapt25.fit(model, batch, batch, steps=2)
        changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("attention25.") for k in changed))

    def test_private_release_must_have_been_protected(self):
        import tempfile
        from pathlib import Path
        from cadbench.organic16 import digest

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "bounded").mkdir()
            index = root / "bounded/index.jsonl"
            index.write_bytes(b"first")
            weights = root / "weights.pt"
            torch.save(dict(private=True, protected_indexes=[digest(index.read_bytes())]), weights)
            adapt25.check_release(weights, root)
            index.write_bytes(b"second")
            with self.assertRaises(ValueError):
                adapt25.check_release(weights, root)
