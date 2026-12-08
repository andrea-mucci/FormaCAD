from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import temporary_development as temporary


class TemporaryDevelopment(unittest.TestCase):
    def test_only_comparisons_and_declared_final_selection(self):
        for arm, count in temporary.check.comparisons(True):
            name = f"{arm}-{count}-5700"
            self.assertEqual(temporary.model_name(name, None)[0], f"{arm[0]}-{count}-5700.pt")
        self.assertEqual(
            temporary.model_name("C12-192000-5702", "C12-192000"), ("C-192000-5702.pt", 12)
        )
        for name, selected in (
            ("test", None),
            ("../A-24000-5700", None),
            ("A-24000-5701", "A-24000"),
            ("A-96000-5701", None),
            ("B-96000-5701", "A-96000"),
        ):
            with self.assertRaises(ValueError):
                temporary.model_name(name, selected)

    def test_only_rescans_and_dev_jobs_without_fitting_or_seals(self):
        check = temporary.check
        calls = []

        def pooled(fn, jobs, workers, init, args=()):
            tasks = list(jobs)
            calls.append((fn, tasks, workers, init, args))
            return tasks

        with (
            TemporaryDirectory() as tmp,
            patch.dict(check.SIZE, train=1, dev=1),
            patch.object(check, "pooled", pooled),
        ):
            root = Path(tmp).resolve()
            temporary.run(root, "prepare", 2)
            self.assertEqual(
                calls[-1],
                (check.prepare_one, [(root, "train", 0), (root, "dev", 0)], 2, check.warm, ()),
            )
            panel = root / "eval" / "panel"
            self.assertEqual(list((root / "eval").iterdir()), [panel])
            for key in check.panel_names("dev"):
                (panel / (key + ".npz")).write_bytes(b"synthetic")
            (root / "models").mkdir()
            checkpoint = root / "models" / "C-96000-5700.pt"
            checkpoint.touch()
            temporary.run(root, "C6-96000-5700", 3)
            fn, tasks, workers, init, args = calls[-1]
            self.assertEqual(
                (fn, workers, init, args), (check.score_one, 3, check.initialize, (checkpoint, 6))
            )
            self.assertEqual([job[2] for job in tasks], sorted(check.panel_names("dev")))
            self.assertTrue(all(job[-2:] == (False, None) for job in tasks))
            (panel / "test-0000-0.npz").touch()
            with self.assertRaisesRegex(ValueError, "development captures"):
                temporary.run(root, "prepare", 2)

    def test_rejects_checkout_and_redirected_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "private root"):
                temporary.run(root, "prepare", 1)
            (root / ".git").rmdir()
            (root / "other").mkdir()
            (root / "eval").symlink_to(root / "other", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "redirected"):
                temporary.run(root, "prepare", 1)
