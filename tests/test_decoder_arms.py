"""Fresh sensor draws, shared recurrence, closed-loop control and local budget guards."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.data import camera, readable
from formacad.kernel import program as kernel
from formacad.models import program
from scripts import train_decoders as training


def batch(*examples):
    return [torch.from_numpy(np.stack(items)) for items in zip(*examples, strict=True)]


class DecoderArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = [["box", 80, 60, 30], ["move", 1, 2, 3]]
        cls.cut = [["blind", "top", 3, 4, 10, 8], ["linear", 2, 14, 0]]
        cls.code = [cls.stock[0], *cls.cut, cls.stock[1]]
        triangles = kernel.triangles(cls.code)
        cls.poses = [readable.clean(triangles, [20, i]) for i in range(2)]
        cls.obs = readable.present(cls.poses, 33)
        cls.pair = [
            lambda obs=obs: camera.render(kernel.triangles(cls.stock), obs) for obs in cls.poses
        ]

    def test_schedule_and_fresh_measurement_bank(self):
        for count in training.SIZES:
            order = training.schedule(count, 1)
            self.assertEqual(len(order) * training.BATCH, 600000)
            self.assertEqual(sorted(order[: count // 64]), list(range(0, count, 64)))
            self.assertTrue(set(order) <= set(range(0, count, 64)))
        self.assertEqual(sum(training.perturbation(100, i) for i in range(500)), 150)
        first, _ = training.encode(self.code, self.poses, [5, 6])
        second, _ = training.encode(self.code, self.poses, [5, 7])
        self.assertFalse(np.array_equal(first[0], second[0], equal_nan=True))
        noisy = readable.present(self.poses, [5, 6])
        np.testing.assert_equal(first[1], program.measure(noisy).astype(np.float32))
        self.assertFalse(np.array_equal(first[1][:7], second[1][:7]))
        self.assertEqual(first[2].sum(), 0)

    def test_parameter_budget_and_recurrent_deep_supervision(self):
        torch.manual_seed(6)
        for arm in "ABC":
            model = program.Program(128, arm=arm)
            self.assertTrue(5_000_000 <= sum(p.numel() for p in model.parameters()) <= 8_000_000)
        args = batch(training.encode(self.code, self.poses, [1])[0])
        self.assertEqual(len(model.decoder.layers), 1)
        with patch.object(program, "_stage_loss", wraps=program._stage_loss) as stage:
            loss = program.loss(model, *args)
            self.assertEqual(stage.call_count, 6)
            for call in stage.call_args_list:
                call.args[1][0].retain_grad()
            loss.backward()
            for call in stage.call_args_list:
                self.assertGreater(float(call.args[1][0].grad.abs().sum()), 0)
        self.assertGreater(float(model.decoder.layers[0].linear1.weight.grad.abs().sum()), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            torch.save(
                dict(
                    version=program.ONLINE_VERSION,
                    arm="C",
                    operations=list(program.OPS),
                    weights=model.state_dict(),
                ),
                path,
            )
            longer = program.load(path, passes=12)
            self.assertEqual(longer.passes, 12)
            with torch.no_grad():
                self.assertEqual(len(longer.stages(*args[:-1], supervise=True)), 12)
            with self.assertRaises(ValueError):
                program.load(path, passes=7)

    def test_feedback_supervises_one_action_and_stop(self):
        model = program.Program(128, arm="B")
        examples = []
        for target in (self.cut, []):
            state = [(True, target, self.pair)]
            encoded, kind = training.encode(self.code, self.poses, [9], state, True)
            self.assertEqual(kind, 5 if target else 4)
            self.assertEqual(
                np.count_nonzero(encoded[-1][program.CUT, 0] != program.NULL), int(bool(target))
            )
            examples.append(encoded)
        for i in range(100):
            encoded, kind = training.encode(
                self.code, self.poses, [i], [(False, self.cut, self.pair)]
            )
            if kind == 1:
                examples.append(encoded)
                break
        self.assertEqual(len(examples), 3)
        self.assertTrue(np.isnan(examples[-1][0][6:]).all())
        args = batch(*examples)
        loss = program.loss(model, *args)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.stop.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.image[1].weight.grad[:, 12:].abs().sum()), 0)

    def test_feedback_retries_build_and_stops_with_last_executable_program(self):
        model = program.Program(128, arm="B").eval()
        invalid = [self.stock[0], ["through", "top", 500, 600, 4], self.stock[-1]]
        choices = [iter([self.stock]), iter([invalid, self.code]), iter([None])]
        with patch.object(program, "_ranked", side_effect=choices) as rank:
            self.assertEqual(program.predict(model, self.obs), self.code)
            self.assertEqual(rank.call_count, 3)
            self.assertEqual(rank.call_args_list[-1].args[-1], self.code)
        with patch.object(program, "_ranked", side_effect=lambda *args: iter([self.stock])) as rank:
            self.assertEqual(program.predict(model, self.obs), self.stock)
            self.assertEqual(rank.call_count, 10)

    def test_ranked_action_contains_one_pattern_and_stop_is_a_competitor(self):
        model = program.Program(128, arm="B").eval()
        pixels, values, hints, anchors, _ = batch(training.encode(self.code, self.poses, [2])[0])
        with torch.no_grad():
            outputs = model(torch.cat([pixels, pixels], 1), values, hints, anchors)
            op, face, count = outputs[:3]
            count.fill_(-20)
            count[:, program.REPEAT.start, 2] = 20
            op.fill_(-20)
            op[:, program.CUT.start, program.OPS.index("through")] = 20
            op[:, program.REPEAT.start, program.OPS.index("linear")] = 20
            face.fill_(-20)
            face[:, program.CUT.start, 0] = 20
            model.stop.weight.zero_()
            model.stop.bias.zero_()
            choices = program._ranked(model, outputs, values, values[0].numpy(), self.stock)
            choice = next(choices)
            self.assertEqual([row[0] for row in choice], ["box", "through", "linear", "move"])
            self.assertIsNone(next(choices))

    def test_shard_integrity_and_prepaid_restart_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "shard-000000.npz"
            path.write_bytes(b"frozen")
            manifest = [dict(start=0, sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
            (directory / "manifest-64.json").write_text(json.dumps(manifest))
            _, stamps = training.binding(directory, 64)
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "changed"):
                training.binding(directory, 64)
            with self.assertRaisesRegex(ValueError, "replaced"):
                training._checked(directory, 0, stamps, None)
            clock = directory / "gpu-seconds"
            ledger = training.Ledger(clock, limit=90)
            with ledger.charge(sync=lambda: None):
                self.assertEqual(training.Ledger(clock, limit=90).used, 60)
            ledger.settle()
            self.assertLess(training.Ledger(clock, limit=90).used, 60)
            clock.write_text("89")
            with (
                self.assertRaisesRegex(ValueError, "exhausted"),
                training.Ledger(clock, limit=90).charge(sync=lambda: None),
            ):
                self.fail("over-budget operation started")

    def test_loader_resumes_shard_position_with_a_fresh_sensor_stream(self):
        def dataset(attempt, skip):
            return training.Presentations(None, None, [{}], "A", 24000, 7, attempt, skip)

        full = dataset(0, 0)
        resumed = dataset(1, 11)
        self.assertEqual(len(full) - len(resumed), 11)
        np.testing.assert_equal(full.order[11:], resumed.order[resumed.skip :])
        with patch.object(training, "_checked", return_value=[(self.code, self.poses)] * 64):
            original, categories = full[11]
            fresh, _ = resumed[0]
            self.assertEqual(categories.tolist(), [64, 0, 0, 0, 0, 0])
            self.assertFalse(np.array_equal(original[0], fresh[0], equal_nan=True))
            self.assertFalse(np.array_equal(original[0][0], original[0][1], equal_nan=True))
            self.assertEqual(tuple(fresh[0].shape), (64, 6, 128, 128))
            self.assertTrue(torch.isfinite(fresh[1][:, :12]).all())

    def test_optimizer_snapshot_resume_preserves_moments_and_rejects_plan_swap(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())

        def update(model, optimizer):
            optimizer.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()

        update(model, optimizer)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            plan = dict(arm="A", sha256=["sealed"])
            record = dict(steps=1, categories=[64, 0, 0, 0, 0, 0], history=[dict(step=1)])
            training._save(
                path,
                dict(
                    plan=plan,
                    record=record,
                    weights=training._host(model.state_dict()),
                    optimizer=training._host(optimizer.state_dict()),
                ),
            )
            with self.assertRaisesRegex(ValueError, "different training"):
                training._resume(path, dict(plan, sha256=["changed"]))
            saved = training._resume(path, plan)
            restored = torch.nn.Linear(2, 1)
            restored.load_state_dict(saved["weights"])
            other = torch.optim.AdamW(restored.parameters())
            other.load_state_dict(saved["optimizer"])
            update(model, optimizer)
            update(restored, other)
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    def test_cpu_and_gpu_idle_independently_until_cool(self):
        with (
            patch.object(training, "_sensor") as sensor,
            patch.object(training.time, "sleep") as pause,
        ):
            sensor.return_value.read_text.side_effect = ["94000", "93000", "89000", "86000"]
            training.rest_cpu()
            self.assertEqual(pause.call_count, 2)
            pause.reset_mock()
            cooler = training.Cooling()
            with patch.object(training.subprocess, "check_output", side_effect=["91", "87", "84"]):
                cooler.wait()
            self.assertEqual(cooler.peak, 91)
            self.assertEqual(pause.call_count, 2)

    def test_manifest_free_binding_matches_local_seal_and_caps_large_devices(self):
        for size in (6 * 2**30, 24 * 2**30, 80 * 2**30):
            self.assertLess(training.allocation_fraction(size) * size, 5_300_000_000)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(training, "_sensor", return_value=None),
        ):
            directory = Path(tmp)
            entries = []
            for start in (0, 64):
                data = f"synthetic-{start}".encode()
                (directory / f"shard-{start:06d}.npz").write_bytes(data)
                entries.append(dict(start=start, sha256=hashlib.sha256(data).hexdigest()))
            derived = training.binding(directory, 128, derive=True)
            self.assertEqual(len(list(directory.iterdir())), 2)
            with self.assertRaises(FileNotFoundError):
                training.binding(directory, 192, derive=True)
            (directory / "manifest-128.json").write_text(json.dumps(entries))
            self.assertEqual(derived, training.binding(directory, 128))
            (directory / "shard-000064.npz").write_bytes(b"changed")
            self.assertNotEqual(derived[0], training.binding(directory, 128, derive=True)[0])
            with self.assertRaisesRegex(ValueError, "changed shard"):
                training.binding(directory, 128)

    def test_timing_prefix_is_not_a_production_option(self):
        training.validate_size(2560, True)
        training.validate_size(96000, False)
        with self.assertRaisesRegex(ValueError, "timing"):
            training.validate_size(2560, False)
        with self.assertRaisesRegex(ValueError, "timing"):
            training.validate_size(64, True)
        order = training.schedule(2560, 123)[: training.TIMING_STEPS]
        self.assertEqual(sorted(order), list(range(0, 2560, 64)))
