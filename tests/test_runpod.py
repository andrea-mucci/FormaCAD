import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from cadbench import runpod as rp


def gpu(speed):
    return dict(
        preset="target",
        device="cuda",
        device_name="NVIDIA GeForce RTX 4090",
        precision="bf16 autocast",
        context=2048,
        parameters=97536768,
        batch_size=4,
        accumulation=16,
        warmup_steps=2,
        tokens=10000000,
        checkpoint_verified=True,
        checkpoint={"verified": True},
        tokens_per_second=speed,
        peak_gpu_allocated_bytes=7 * 2**30,
        peak_gpu_reserved_bytes=8 * 2**30,
        versions={"torch": "test"},
    )


class Runner(unittest.TestCase):
    def test_archive_median_rejection_and_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rp.dump(
                out / "hardware.json",
                dict(
                    rehearsal=False,
                    gpu=gpu(1)["device_name"],
                    torch="test",
                    source_sha256=rp.fingerprint(),
                ),
            )
            rp.dump(out / "selection.json", {"batch": 4})
            rp.dump(out / "status.json", {"state": "running"})
            samples = [gpu(v) for v in (60000, 40000, 50000)]
            for i, r in enumerate(samples, 1):
                p = out / f"repeat-{i}"
                p.mkdir()
                rp.dump(p / "summary.json", r)
            summary = rp.aggregate(samples, 4, False, 0.89, rp.read(rp.CAD))
            rp.dump(out / "summary.json", summary)
            (out / "REPORT.md").write_text("test")
            (out / "checkpoint.pt").write_text("excluded")
            rp.bundle(out)
            z = out / "results.zip"
            with self.assertRaises(ValueError):
                rp.verify_archive(z)
            rp.dump(out / "status.json", {"state": "complete"})
            rp.bundle(out)
            v = rp.verify_archive(z)
            self.assertEqual(v["median_tokens_per_second"], 50000)
            self.assertAlmostEqual(v["projection_2b"]["hours"], 50000 / 3600)
            with zipfile.ZipFile(z) as f:
                self.assertNotIn("checkpoint.pt", f.namelist())
            summary["median_tokens_per_second"] = 1
            rp.dump(out / "summary.json", summary)
            rp.bundle(out)
            with self.assertRaises(ValueError):
                rp.verify_archive(z)

    def test_invalid_trials(self):
        for key, value in [
            ("device", "cpu"),
            ("tokens", 9999999),
            ("context", 64),
            ("checkpoint_verified", False),
            ("tokens_per_second", float("nan")),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                rp.verified({**gpu(50000), key: value}, False, 4, 10000000, 2)
        with self.assertRaises(ValueError):
            rp.aggregate([gpu(50000)], 4, False, 0.89, {})

    def test_only_sweep_oom_is_skippable(self):
        with tempfile.TemporaryDirectory() as tmp:

            def fail(cmd, **kw):
                kw["stdout"].write("torch.OutOfMemoryError: CUDA out of memory")
                return SimpleNamespace(returncode=1)

            with patch.object(rp.subprocess, "run", side_effect=fail):
                self.assertIsNone(rp.trial(Path(tmp), "sweep-8", 8, 262144, 1, False, True))
                with self.assertRaises(RuntimeError):
                    rp.trial(Path(tmp), "repeat-1", 8, 10000000, 2, False)
