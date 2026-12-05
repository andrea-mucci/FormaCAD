from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import unified19 as u, unified19_train as train, unified19_eval as ev
from cadbench import unified19_external as ext, organic16_demo as demo, multi17
from cadbench.learn18_geometry import descriptors
from cadbench.multi17_shapes import mesh
from cadbench.organic16_mesh import targets


class Unified(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous)
        cls.arrays = targets(mesh("pear", "tall", "twisted", 3))[1]
        p, v = multi17.features(cls.arrays)
        cls.stats = torch.tensor(
            np.stack(descriptors(p.numpy(), v.numpy())[:2]), dtype=torch.float32
        )
        with torch.random.fork_rng():
            torch.manual_seed(9)
            cls.model = u.Unified().eval()

    def test_masks_remove_hidden_inputs(self):
        x = self.stats[None].repeat(2, 1, 1)
        words = torch.tensor([u.tokens("thin elongated"), u.tokens("thick oval")])
        visible = u.visibility(["points"]).expand(2, -1)
        x[1, 1] = float("nan")
        y = self.model(x, words, visible)
        torch.testing.assert_close(y[0], y[1])
        self.assertTrue(torch.isfinite(y).all())

    def test_combined_attention_uses_visible_tokens(self):
        x = self.stats[None].clone().requires_grad_()
        words = torch.tensor([u.tokens("thin elongated")])
        self.model.zero_grad()
        self.model(x, words, torch.ones(1, 3, dtype=torch.bool))[0, 0].backward()
        self.assertTrue((x.grad.abs().sum(-1) > 0).all())
        self.assertGreater(self.model.word.weight.grad.abs().sum().item(), 0)
        self.assertGreater(
            self.model.attention.layers[0].self_attn.in_proj_weight.grad.abs().sum().item(), 0
        )

    def test_partial_arrays_and_all_subsets(self):
        for mask in train.MASKS:
            modes = [name for name, active in zip(u.MODALITIES, mask) if active]
            text = "flat oval" if mask[2] else None
            vector = u.encode(self.model, self.arrays, text, modes)
            ids = u.tokens(text) if text else [0] * 4
            with torch.inference_mode():
                reference = self.model(self.stats[None], torch.tensor([ids]), mask[None])[0]
            torch.testing.assert_close(vector, reference)
            self.assertAlmostEqual(vector.norm().item(), 1.0, places=5)
        for mode, keys in (("points", ["points_mm"]), ("views", ["depth_mm", "mask", "pitch_mm"])):
            partial = {k: self.arrays[k] for k in keys}
            a = u.encode(self.model, partial, modalities=[mode])
            b = u.encode(self.model, self.arrays, modalities=[mode])
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_controlled_text(self):
        variants = [u.tokens(u.caption(self.stats[0], i)) for i in range(4)]
        self.assertEqual(len(set(map(tuple, variants))), 4)
        self.assertEqual(u.tokens("thin flat"), u.tokens("thin"))
        for text in ("unknown object", "not thin", "flat thick"):
            with self.assertRaises(ValueError):
                u.tokens(text)
        with self.assertRaises(ValueError):
            u.encode(self.model, modalities=[])
        with self.assertRaises(ValueError):
            u.encode(self.model, text="flat", modalities=["points"])

    def test_compatible_positives_and_ties(self):
        score = torch.tensor([[0.9, 0.9, 0.2], [0.3, 0.1, 0.3]])
        positive = torch.tensor([[True, True, False], [False, False, True]])
        report = ev.hits(score, positive)
        self.assertEqual(report["top1"], 1)
        self.assertEqual(report["top5"], 2)
        self.assertEqual(ev.aggregate([{"x": report}] * 3)["x"]["queries"], 6)

    def test_synthetic_fit_reload_and_search(self):
        stats = self.stats.numpy()[None, None].repeat(4, 0).repeat(2, 1)
        stats[:, :, :, 0] *= np.linspace(0.3, 1.0, 4)[:, None, None]
        with torch.random.fork_rng():
            model = train.fit(stats, stats[:, 0, 0], steps=2)
            repeated = train.fit(stats, stats[:, 0, 0], steps=2)
        for a, b in zip(model.parameters(), repeated.parameters()):
            torch.testing.assert_close(a, b)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            torch.save(dict(schema=u.SCHEMA, vocab=u.VOCAB, model=model.state_dict()), path)
            gallery = Path(tmp) / "one.npz"
            np.savez(gallery, **self.arrays)
            rows = u.rank(u.load(path), None, "flat", ["text"], [gallery], "views")
            self.assertTrue(np.isfinite(rows[0]["cosine"]))

    def test_evaluation_license_is_checked_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = demo.fixture(Path(tmp), "fixture", demo.pod(4))
            label = "Creative Commons - Attribution"
            r.update(intended_use="evaluation_only", revision="a" * 40)
            r["rights"].update(license=label, local_evaluation="allow", weight_release="deny")
            r["evidence"] = dict(
                project_license=label,
                file_license=label,
                source=r["source"],
                dataset_revision=r["revision"],
                source_sha256=r["sha256"],
            )
            ext.permission(r)
            r["evidence"]["file_license"] = "unspecified"
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                ext.permission(r)
