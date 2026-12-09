"""Optional feedback generation must retain every paired design and every valid state."""

from collections import Counter
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.data import readable
from formacad.eval import scan_frame
from formacad.models import detail, program
from scripts import scan_prefixes, train_detail


class ScanPrefixes(unittest.TestCase):
    def test_curved_cut_recovery_and_cpu_update(self):
        # The default OCCT integral on the first subtraction can *increase*
        # by 310 mm³, while tighter integration finds 2989 mm³ removed.
        index = 32000384
        code, tri = readable.sample(index)
        pair = [scan_frame.capture(code, tri, seed) for seed in (index, index + 1)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(readable, "SHARD", 1):
            source, output = (Path(tmp) / name for name in ("source.npz", "prefix.npz"))
            np.savez(
                source,
                program=[[json.dumps(v[0]) for v in pair]],
                center_mm=[[v[2]["center_mm"] for v in pair]],
                pitch_mm=[[v[2]["pitch_mm"] for v in pair]],
            )
            stats = scan_prefixes.build(source, output, 0)
            self.assertEqual(stats["completed"], 2)
            self.assertEqual(stats["failed"], 0)
            self.assertEqual(stats.get("precise_checks", 0), stats.get("precise_recoveries", 0))
            label, _, obs = pair[0]
            args = train_detail.all_states(
                output,
                scan_prefixes.common.digest(source),
                [0],
                [json.dumps(label)],
                [obs["pitch_mm"]],
            )
        self.assertEqual(len(args[0]), 3 + len(readable.split(label)[1]))
        pixels, bank, hints, anchors = program._input(readable.noisy(obs, index))
        inputs = [torch.as_tensor(x)[None] for x in (pixels, bank.astype("f4"), hints, anchors)]
        batch = train_detail.expand((*inputs, None), *(torch.from_numpy(a) for a in args))
        model = detail.Detail("B")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = model.stop.weight.detach().clone()
        loss = program.loss(model, *batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.stop.weight))

    def test_replay_failed_projected_stock_preserves_order_pose_and_action(self):
        # OCCT may reject the transformed stock on this pose even though the
        # original stock and all its prefixes were independently validated.
        source = readable._sample(18)
        original, meshes, _ = source
        label, _, frame = scan_frame.capture(original, meshes[-1], [18, 0])
        matrix, _ = scan_frame.pose(meshes[-1], [18, 0])
        angle = math.atan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1])
        c, s = math.cos(angle), math.sin(angle)
        expected = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        with patch.object(readable, "_sample", return_value=source):
            moved = scan_prefixes.projected_meshes(18, 0, label, frame)
            for before, after in zip(meshes, moved, strict=True):
                np.testing.assert_allclose(
                    after, (before - original[-1][1:]) @ expected.T + label[-1][1:], atol=1e-12
                )
            wrong = label[:-1] + [["move", 0, 0, 0]]
            with self.assertRaisesRegex(ValueError, "label differs"):
                scan_prefixes.projected_meshes(18, 0, wrong, frame)
            with self.assertRaisesRegex(ValueError, "frame differs"):
                scan_prefixes.projected_meshes(18, 0, label, dict(frame, pitch_mm=-1))
            counts = Counter()
            # Exercise the recovery branch even on kernels that accept this stock.
            with patch.object(scan_prefixes, "meshes", side_effect=ValueError("invalid stock")):
                actions, images = scan_prefixes.states(
                    label, frame, "scan-prefix:18:0", counts=counts, source=(18, 0)
                )
            self.assertEqual(counts["projected_recoveries"], 1)
            self.assertEqual(actions[:-1], [[], *readable.split(label)[1], []])
            self.assertEqual(len(images), len(actions))
            self.assertTrue(np.isfinite(images[-1]).any())
            with patch.object(scan_prefixes, "meshes", return_value=moved):
                reference, renders = scan_prefixes.states(label, frame, "scan-prefix:18:0")
            self.assertEqual(actions, reference)
            np.testing.assert_array_equal(images, renders)

    def test_normal_path_preserves_meshes_and_noop_is_rejected(self):
        stock, pose = [["box", 80, 60, 30]], [["move", 1, 2, 3]]
        groups = [[["blind", "top", 5, 6, 9, 8]]]
        counts = Counter()
        actual = scan_prefixes.meshes(stock, groups, pose, counts)
        expected, _ = readable._sequence(*readable._base(stock), groups, pose)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(counts["precise_checks"], 0)
        with self.assertRaisesRegex(ValueError, "ineffective tool"):
            scan_prefixes.meshes(stock, groups * 2, pose, counts)
        self.assertEqual(counts["precise_checks"], 1)
        self.assertEqual(counts["precise_recoveries"], 0)

    def test_failure_counts_all_poses_and_prevents_release(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(readable, "SHARD", 1):
            source, output = (Path(tmp) / name for name in ("source.npz", "prefix.npz"))
            np.savez(
                source,
                program=[["[]", "[]"]],
                center_mm=np.zeros((1, 2, 3)),
                pitch_mm=np.ones((1, 2)),
            )
            with patch.object(scan_prefixes, "states", side_effect=[ValueError(), RuntimeError()]):
                stats = scan_prefixes.build(source, output, 0)
            self.assertFalse(output.exists())
            self.assertEqual(stats["failed"], 2)
            self.assertEqual(stats["error_ValueError"], 1)
            self.assertEqual(stats["error_RuntimeError"], 1)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                scan_prefixes.release([(None, stats)], 1)
