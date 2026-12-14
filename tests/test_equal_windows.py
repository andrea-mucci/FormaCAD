from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.eval import resolution
from formacad.kernel import program
from formacad.models import opening_specialist as specialist
from scripts import equal_windows, fine_windows, train_specialist, window_examples

BOX = ["box", 56, 49, 18]
MOVE = ["move", -1, 2, 1]
CODE = [BOX, ["through", "top", 0, 0, 5], MOVE]


def native_meta(windows):
    image = torch.ones((1, 6, 128, 128))
    _, meta = specialist.native(
        image,
        image.bool(),
        torch.zeros(len(windows), dtype=torch.long),
        torch.tensor([w.view for w in windows]),
        torch.tensor([(w.x, w.y) for w in windows], dtype=torch.float32),
        torch.tensor([w.span for w in windows], dtype=torch.float32),
        torch.ones(1),
    )
    return meta.numpy()


class EqualWindowsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = program.triangles(CODE)
        cls.obs = dict(center_mm=np.array(MOVE[1:], dtype=float), pitch_mm=np.asarray(0.75))

    def test_equal_edges_and_fresh_local_rays_match_independent_256_scanner(self):
        # The second centre rounds up in V2's float32 cast before the anchor.
        windows = [specialist.Window(1, v, 63.91, 64.99999997, 6.7) for v in range(6)]
        target = resolution.native256(self.mesh, self.obs)
        depth, valid, meta = equal_windows.render(self.mesh, self.obs, windows)
        self.assertEqual(depth.shape, (6, 2, 64, 64))
        np.testing.assert_array_equal(meta, native_meta(windows))
        for i in range(6):
            area = (i % 3, slice(100, 164), slice(96, 160))
            for j, view in enumerate((i, (i + 3) % 6)):
                prefix = "negative_" if view >= 3 else ""
                sign = -1 if view >= 3 else 1
                np.testing.assert_array_equal(valid[i, j], target[prefix + "mask"][area])
                np.testing.assert_allclose(
                    depth[i, j], sign * target[prefix + "depth_mm"][area], atol=2e-6
                )
        # Independent ray samples resolve curvature even within a native cell.
        cells = valid[2, 0].reshape(32, 2, 32, 2).sum((1, 3))
        self.assertTrue(((cells > 0) & (cells < 4)).any())

    def test_off_frame_rays_do_not_wrap(self):
        mesh = program.triangles([["box", 150, 150, 20], MOVE])
        windows = [specialist.Window(1, 2, 0.1, 127.9, 8)]
        depth, valid, _ = equal_windows.render(mesh, self.obs, windows)
        self.assertEqual(valid[0, 0].sum(), 34 * 32)
        self.assertTrue((depth[~valid] == 0).all())

    def test_capture_isolated_from_classifier_and_blind_to_kind(self):
        args = dict(sigma=0.1, dropout=0.12)
        seed = [63, 130000001]
        draft = [BOX, ["blind", "top", 1.1, 0, 5, 6], ["linear", 2, 10, 0], MOVE]
        with patch.object(equal_windows, "acquire", wraps=equal_windows.acquire) as sensor:
            measured = equal_windows.capture(self.obs, draft, None, self.mesh, seed, **args)
        self.assertAlmostEqual(sensor.call_args.args[2][0].x, 63.5 + 1.1 / 0.75)
        self.assertEqual(measured.indices, (1, 1))
        self.assertEqual(measured._fields, ("indices", "image", "meta"))
        self.assertTrue((measured.image[:, ::2][measured.image[:, 1::2] == 0] == 0).all())
        draft[1] = ["through", "top", 1.1, 0, 5]
        again = equal_windows.capture(self.obs, draft, None, self.mesh, seed, **args)
        np.testing.assert_array_equal(measured.image, again.image)
        np.testing.assert_array_equal(measured.meta, again.meta)
        other = equal_windows.capture(self.obs, draft, None, self.mesh, 129, **args)
        self.assertFalse(np.array_equal(measured.image, other.image))
        model = equal_windows.HalfPitch().eval()
        predictions = equal_windows.predict(model, measured)
        self.assertEqual(set(predictions), {1})
        self.assertAlmostEqual(sum(predictions[1].values()), 1, places=5)
        empty = equal_windows.capture(self.obs, None, None, None, 1, **args)
        self.assertEqual(equal_windows.predict(model, empty), {})

    @torch.inference_mode()
    def test_unchanged_initialization_and_lossless_two_channel_transport(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(train_specialist.SEED)
            native = specialist.Specialist("V2").eval()
            torch.manual_seed(train_specialist.SEED)
            model = equal_windows.HalfPitch().eval()
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, native.state_dict()[key]))
        windows = [specialist.Window(1, 2, 64.2, 65.7, 7)]
        for condition in ("ordinary", "patch", "correlated"):
            args = dict(seed=17, sigma=0.4, dropout=0.07, condition=condition)
            image, meta = equal_windows.acquire(self.mesh, self.obs, windows, **args)
            packed, same = equal_windows._pack(self.mesh, self.obs, windows, **args)
            np.testing.assert_array_equal(meta, same)
            self.assertEqual(packed.shape, (1, 2, 64, 64))
            actual = model(torch.from_numpy(packed), torch.from_numpy(meta))
            expected = model(torch.from_numpy(image).half(), torch.from_numpy(meta))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_compare_counts_missing_cuts_and_patterns_once(self):
        truth = [
            BOX,
            ["counterbore", "top", -10, 0, 3, 0, 6, 2],
            ["linear", 2, 15, 0],
            ["through", "top", -10, 10, 4],
            ["pocket", "bottom", 4, 7, 7, 14, 3],
            MOVE,
        ]
        code = [BOX, ["blind", "top", 5, 0, 6, 3], ["through", "top", -10, 10, 4], MOVE]

        def scores(*kinds):
            return {
                i: {k: float(k == kind) for k in specialist.CLASSES}
                for i, kind in enumerate(kinds, 1)
            }

        v2 = scores("counterbore", "other")
        v4 = scores("countersink", "through")
        case = equal_windows.compare(truth, code, 1, v2, v4)
        self.assertEqual(
            case["all/4-8"],
            dict(n=3, found=2, network=1, V2=1, V4=1, V2_only=1, V4_only=1),
        )
        self.assertEqual(case["step/6-8"]["V2"], 1)
        self.assertEqual(case["through/4-6"]["V4"], 1)
        self.assertEqual(case["pocket/all"]["found"], 0)
        failed = equal_windows.compare(truth, None, 1, {}, {})
        result = equal_windows.combine([case, failed])
        self.assertEqual(result["all/all"]["n"], 6)
        self.assertEqual(result["all/all"]["found"], 2)
        self.assertEqual(result["step/4-6"]["n"], 0)
        for label, probabilities in (("V2", v2), ("V4", v4)):
            baseline = specialist.summarize(specialist.probe(truth, code, probabilities, 1))
            for key, counts in baseline["bins"].items():
                self.assertEqual(counts["n"], result[key]["found"])
                self.assertEqual(counts["specialist"], result[key][label])

    def test_synthetic_release_receipts_and_native_annotation_parity(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.multiple(train_specialist, SHARD=1, COUNT=1, OTHER=1),
        ):
            root = Path(temp)
            cache = root / "specialist/windows"
            cache.mkdir(parents=True)
            data = []
            for start, extra in window_examples.plan():
                rng = np.random.default_rng([train_specialist.SEED, start, int(extra)])
                choice = rng.integers(2, size=1)[0]
                code, _, _, windows = fine_windows._reference(0, extra, choice)
                labels = [
                    specialist.CLASSES.index("other" if extra else code[w.index][0])
                    for w in windows
                ]
                if not extra:
                    windows.append(specialist.Window(-1, 0, 60.25, 70.31, 8))
                    labels.append(specialist.CLASSES.index("none"))
                rows = (np.zeros(len(labels), dtype=int), windows, labels)
                data.append(window_examples.describe(rows, int(rng.integers(2**63 - 1))))
            path = root / "crops.npz"
            locations, indices, noise = zip(*data, strict=True)
            np.savez(
                path,
                locations=np.concatenate(locations),
                indices=np.concatenate(indices, axis=1),
                noise=np.asarray(noise, dtype="<i8"),
                counts=[len(c) for c in locations],
            )
            proofs, shards, totals, annotations = [], {}, Counter(), []
            for desc in fine_windows._descriptors(path):
                settings = fine_windows._settings(desc[3], "cpu")
                job = cache, desc, settings
                name, proof = fine_windows._worker(job, equal_windows.V4)
                self.assertEqual(fine_windows._worker(job, equal_windows.V4), (name, proof))
                with self.assertRaises(ValueError):
                    fine_windows._worker(job)  # No accidental quarter-pitch reuse.
                proofs.append(proof)
                shards[name] = proof["sha256"]
                totals.update(specialist.CLASSES[k] for k in desc[6])
                annotations.append(
                    window_examples.annotation_digest(
                        dict(labels=desc[6], meta=native_meta(desc[5]))
                    )
                )
            folder = cache.parent
            digest = fine_windows.common.digest
            release = folder / "windows.json"
            release.write_text(
                json.dumps(
                    dict(
                        protocol="V4",
                        side=64,
                        zoom=2,
                        layer_layout="V4",
                        designs=1,
                        other=1,
                        counts=dict(totals),
                        shards=shards,
                        proofs=proofs,
                        peak_bytes=0,
                        crops=digest(path),
                    )
                )
            )
            images, _, _ = train_specialist.arrays(folder, "V4", shape=(2, 64, 64))
            self.assertEqual(images.shape, (sum(totals.values()), 2, 64, 64))
            model = equal_windows.HalfPitch().eval()
            weights = folder / "V4.pt"
            torch.save(
                dict(
                    schema=specialist.SCHEMA,
                    variant="V4",
                    classes=specialist.CLASSES,
                    weights=model.state_dict(),
                    source=digest(release),
                ),
                weights,
            )
            with self.assertRaises(ValueError):
                specialist.load(weights)
            (folder / "V4.json").write_text(
                json.dumps(
                    dict(
                        samples=0,
                        source=digest(release),
                        peak_bytes=0,
                        weights=digest(weights),
                        parameters=sum(p.numel() for p in model.parameters()),
                        examples=sum(totals.values()),
                        updates=train_specialist.EPOCHS,
                    )
                )
            )
            paired = root / "regenerated.json"
            original = dict(crops=digest(path), annotations=annotations, counts=dict(totals))
            paired.write_text(json.dumps(original))
            equal_windows.verify(root, path, paired=paired)
            annotations.reverse()
            paired.write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                equal_windows.verify(root, path, paired=paired)

    def test_cli_blocks_local_or_mixed_training(self):
        for flags in (["--temporary", "--train"], ["--verify", "--train"]):
            with (
                patch.dict("os.environ", {}, clear=True),
                patch("sys.argv", ["equal", "root", "crops.npz", *flags]),
                patch.object(equal_windows.private_io, "disable_crash_dumps"),
                patch.object(fine_windows, "prepare") as prepare,
                patch.object(train_specialist, "train") as train,
                patch("torch.set_num_threads"),
            ):
                with self.assertRaises(ValueError):
                    equal_windows.main()
                prepare.assert_not_called()
                train.assert_not_called()
