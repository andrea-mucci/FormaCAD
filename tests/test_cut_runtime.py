import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from formacad.cli import review_cuts
from formacad.data import compound_examples
from formacad.eval import cut_study
from formacad.models import cut_recognition, cut_runtime


class CutRuntime(unittest.TestCase):
    def test_release_order_distinct_seeds_and_legacy_predictions(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            first, second = "a" * 64, "b" * 64
            release = first + ":" + second
            seeds = (17, 4)
            originals = []
            for seed in seeds:
                torch.manual_seed(seed)
                net = cut_recognition.CutEncoder().eval()
                originals.append(net)
                torch.save(
                    dict(seed=seed, release=release, weights=net.state_dict()), root / f"{seed}.pt"
                )
            nets, metadata = cut_runtime.load(root, seeds, first, second)
            self.assertEqual(metadata, [dict(seed=seed) for seed in seeds])
            self.assertTrue(all(not net.training for net in nets))
            for digests in ((second, first), (first,), (release,), (first, second, first)):
                with self.assertRaises(ValueError):
                    cut_runtime.load(root, seeds, *digests)
            for invalid in ((), (17, 17), (True,), ("../4",)):
                with self.assertRaises(ValueError):
                    cut_runtime.load(root, invalid, first, second)
            # Compare against the pre-consolidation composition of the low-level functions.
            _, obs = compound_examples.generate("train", 0)
            tokens, xy = cut_recognition.located_regions(obs)
            controls = cut_study.Controls(
                (cut_recognition.padded(tokens)[None], torch.tensor([[1, 3, -100]])), [(1, 3)]
            )
            for count in (1, 2, 3):
                regions = tokens[np.arange(count) % 2]
                expected = []
                for net in originals:
                    raw = cut_recognition.predict(net, regions)
                    expected.append(
                        dict(
                            solver=cut_recognition.solve(regions),
                            network=raw,
                            network_solver=cut_recognition.solve(regions, raw[0]),
                        )
                    )
                self.assertEqual(cut_runtime.infer(regions, nets), expected)
                for row, reference in zip(controls.predict(regions, nets), expected, strict=True):
                    self.assertEqual({key: row[key] for key in reference}, reference)

            np.savez(root / "capture.npz", **obs)
            for name, value in (("original", first), ("expanded", second)):
                (root / name).write_text(value + "\n")
            review_cuts.run(
                root / "capture.npz",
                root,
                root / "original",
                seeds,
                root / "out",
                root / "expanded",
            )
            review = json.loads((root / "out/review.json").read_text())
            self.assertEqual(review["decision"], "ask")
            self.assertFalse(review["approved"])
            self.assertFalse(review["registration_checked"])
            for i, (region, center) in enumerate(zip(review["regions"], xy, strict=True)):
                self.assertEqual(region["observed_center_xy_mm"], center.tolist())
                predictions = [cut_recognition.predict(net, tokens)[0][i] for net in originals]
                self.assertEqual(
                    region["raw_network"],
                    [dict(through=bool(v & 1), counterbore=bool(v & 2)) for v in predictions],
                )

    def test_single_release_and_wrong_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = "c" * 64
            torch.save(
                dict(seed=3, release=release, weights=cut_recognition.CutEncoder().state_dict()),
                root / "3.pt",
            )
            self.assertEqual(cut_runtime.load(root, (3,), release)[1], [dict(seed=3)])
            (root / "3.pt").rename(root / "4.pt")
            with self.assertRaises(ValueError):
                cut_runtime.load(root, (4,), release)
