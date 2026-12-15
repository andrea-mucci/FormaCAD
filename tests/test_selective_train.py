from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.models import opening_specialist as specialist
from scripts import equal_windows, fine_windows, selective_train, train_specialist, window_examples


class SelectiveTrainingTests(unittest.TestCase):
    def test_loss_targets_stepped_cuts_and_penalizes_false_steps(self):
        # Independent calculation from probabilities, including both sides
        # of the focus boundary. No fitted model or optimization is needed.
        probs = torch.arange(1, 10, dtype=torch.float64) / 45
        labels = torch.arange(9)
        logits = probs.log().expand(9, -1)
        meta = torch.zeros(9, 3)
        meta[:, 2] = 9.99
        observed = selective_train.Selective.loss(logits, labels, meta)
        extra = torch.full_like(probs, 1 - probs[3] - probs[4])
        extra[3:5] = probs[3:5]
        torch.testing.assert_close(observed, -probs.log().mean() - extra.log().mean())
        meta[:, 2] = 10
        observed = selective_train.Selective.loss(logits, labels, meta)
        torch.testing.assert_close(observed, -probs.log().mean())
        meta[:, 2] = 6
        logits = torch.zeros(9, 9)
        logits[:, 3:5] = 10000
        extreme = selective_train.Selective.loss(logits, labels, meta)
        self.assertTrue(torch.isfinite(extreme) and extreme > 10000)

    @torch.inference_mode()
    def test_unchanged_half_pitch_sensor_and_layers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(train_specialist.SEED)
            original = equal_windows.HalfPitch().eval()
            torch.manual_seed(train_specialist.SEED)
            selective = selective_train.Selective().eval()
        self.assertEqual(selective.variant, "V5")
        self.assertEqual(sum(p.numel() for p in selective.parameters()), 277881)
        self.assertIs(selective_train.V5.acquire, equal_windows.V4.acquire)
        self.assertIs(selective_train.V5.annotation, equal_windows.V4.annotation)
        for key, tensor in original.state_dict().items():
            self.assertTrue(torch.equal(tensor, selective.state_dict()[key]))
        image = torch.zeros(2, 2, 64, 64).half()
        image[1, 0] = equal_windows.MISSING
        meta = torch.tensor([[0.2, 0.1, 4], [-0.5, 0.2, 11]])
        torch.testing.assert_close(original(image, meta), selective(image, meta), rtol=0, atol=0)

    def test_projection_receipts_checkpoint_and_objective_are_bound(self):
        # Miniature CPU-only release. The fixture uses untrained random weights.
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.multiple(train_specialist, SHARD=1, COUNT=1, OTHER=1),
        ):
            root = Path(temp)
            cache = root / "specialist/windows"
            cache.mkdir(parents=True)
            folder = cache.parent
            inputs = []
            for start, extra in window_examples.plan():
                rng = np.random.default_rng([train_specialist.SEED, start, int(extra)])
                choice = rng.integers(2, size=1)[0]
                code, _, _, windows = fine_windows._reference(0, extra, choice)
                labels = [
                    specialist.CLASSES.index("other" if extra else code[w.index][0])
                    for w in windows
                ]
                rows = (np.zeros(len(labels), dtype=int), windows, labels)
                inputs.append(window_examples.describe(rows, int(rng.integers(2**63 - 1))))
            path = root / "crops.npz"
            locations, indices, noise = zip(*inputs, strict=True)
            np.savez(
                path,
                locations=np.concatenate(locations),
                indices=np.concatenate(indices, axis=1),
                noise=np.asarray(noise, dtype="<i8"),
                counts=[len(c) for c in locations],
            )
            proofs, shards, totals = [], {}, Counter()
            for desc in fine_windows._descriptors(path):
                settings = fine_windows._settings(desc[3], "cpu")
                name, proof = fine_windows._worker((cache, desc, settings), selective_train.V5)
                proofs.append(proof)
                shards[name] = proof["sha256"]
                totals.update(specialist.CLASSES[k] for k in desc[6])
            digest = fine_windows.common.digest
            release = folder / "windows.json"
            summary = dict(
                protocol="V5",
                side=64,
                zoom=2,
                layer_layout="V5",
                designs=1,
                other=1,
                counts=dict(totals),
                shards=shards,
                proofs=proofs,
                peak_bytes=0,
                crops=digest(path),
            )
            release.write_text(json.dumps(summary))
            model = selective_train.Selective().eval()
            weights = folder / "V5.pt"
            record = dict(
                schema=specialist.SCHEMA,
                variant="V5",
                classes=specialist.CLASSES,
                weights=model.state_dict(),
                source=digest(release),
                objective=model.objective,
            )
            torch.save(record, weights)
            with self.assertRaises(ValueError):
                equal_windows.load(weights)
            arrays = train_specialist.arrays(folder, "V5", shape=(2, 64, 64))
            report = dict(
                source=digest(release),
                peak_bytes=0,
                weights=digest(weights),
                parameters=sum(p.numel() for p in model.parameters()),
                examples=sum(totals.values()),
                updates=train_specialist.EPOCHS,
                epochs=[dict(epoch=i + 1) for i in range(train_specialist.EPOCHS)],
                objective=model.objective,
                digest_variant="V4",
                examples_sha256=train_specialist.example_digest("V4", *arrays),
            )
            (folder / "V5.json").write_text(json.dumps(report))
            paired = root / "windows.json"
            previous = copy.deepcopy(summary)
            previous["protocol"] = previous["layer_layout"] = "V4"
            paired.write_text(json.dumps(previous))
            (root / "V4.json").write_text(
                json.dumps(dict(source=digest(paired), examples_sha256=report["examples_sha256"]))
            )
            selective_train.verify(root, path, paired=paired)
            previous["proofs"][0]["settings"] = "00" * 32
            self.assertEqual(
                selective_train.compare(summary, previous), dict(lineage=2, settings=1)
            )
            previous["proofs"][0]["annotations"] = "00" * 32
            with self.assertRaises(ValueError):
                selective_train.compare(summary, previous)
            record["objective"] = dict(model.objective, span_lt_px=20.0)
            torch.save(record, weights)
            with self.assertRaises(ValueError):
                selective_train.load(weights)

    def test_cli_rejects_local_training_and_remote_private_comparison(self):
        for flags, env in (
            (["--temporary", "--train"], {}),
            (["--verify", "--train"], {}),
            (["--temporary", "--paired", "local"], {"RUNPOD_POD_ID": "test"}),
        ):
            with (
                patch.dict("os.environ", env, clear=True),
                patch("sys.argv", ["selective", "root", "crops.npz", *flags]),
                patch.object(selective_train.private_io, "disable_crash_dumps"),
                patch.object(fine_windows, "prepare") as prepare,
                patch.object(train_specialist, "train") as train,
                patch("torch.set_num_threads"),
            ):
                with self.assertRaises(ValueError):
                    selective_train.main()
                prepare.assert_not_called()
                train.assert_not_called()
