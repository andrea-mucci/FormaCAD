"""Synthetic fixtures exercise intake only."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.cli import specimens as cli
from formacad.data import specimens


def save(path, value):
    path.write_text(json.dumps(value))


def prepare(root, tag="p", *, confirmation=False):
    specimens.prepare(root, 1, confirmation=confirmation)
    roster = specimens.read(root, "roster.json")
    roster.update(
        independent_new_groups_checked=True,
        enrolled=[dict(creator=tag, project=tag + "x", specimen=tag + "s", family="group")],
    )
    save(root / "roster.json", roster)


def record(root, tag="p", shift=0, slot=1):
    folder = root / str(slot)
    row = specimens.template()
    row.update(
        reviewer="private-test",
        scanner="scanner-1",
        checked=dict.fromkeys(specimens.ATTEST, True),
        height=dict(instrument="gauge", readings_mm=[9.99, 10.01], bound_mm=0.04),
        interior=dict(instrument="imager", method="ct", observed="sealed"),
    )
    for name in ("height", "interior", "acquisition"):
        (folder / (name + ".log")).write_text(tag + name)
    mask = np.ones((3, 64, 64), dtype=bool)
    for i, key in enumerate(specimens.CONDITIONS):
        row["captures"][key] = dict(protocol_log="fixture")
        np.savez(
            folder / (key + ".npz"),
            center_mm=np.zeros(3),
            pitch_mm=0.5,
            depth_mm=mask * (5.0 + i + shift),
            negative_depth_mm=mask * (-5.0),
            mask=mask,
            negative_mask=mask,
        )
    save(folder / "record.json", row)
    return row


class PhysicalPanel(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "pilot"
        prepare(self.root)
        specimens.register(self.root)
        self.row = record(self.root)
        self.folder = self.root / "1"

    def test_repeat_and_reference_sealed(self):
        specimens.seal_panel(self.root)
        (row,) = specimens.load_panel(self.root)
        self.assertAlmostEqual(row["height_mm"], 10)
        self.assertAlmostEqual(row["uncertainty_mm"], 0.05)
        self.assertEqual(row["interior"], "sealed")
        self.assertEqual(set(row["captures"]), set(specimens.CONDITIONS))
        (self.folder / "height.log").write_text("changed")
        with self.assertRaises(ValueError):
            specimens.load_panel(self.root)

    def test_unavailable_retained(self):
        failed = dict(failed="unavailable")
        for key in ("height", "interior"):
            self.row[key] = failed
            (self.folder / (key + ".log")).unlink()
        self.row["captures"]["partial"] = failed
        (self.folder / "partial.npz").unlink()
        save(self.folder / "record.json", self.row)
        (row,) = specimens.seal_panel(self.root)
        self.assertIsNone(row["height_mm"])
        self.assertIsNone(row["interior"])
        self.assertIsNone(row["captures"]["partial"])

    def test_attestations_bounds_and_independent_instruments(self):
        for change in (
            dict(checked=dict.fromkeys(specimens.ATTEST, 1)),
            dict(scanner="Gauge"),
            dict(interior=dict(self.row["interior"], method="exterior")),
            dict(height=dict(self.row["height"], readings_mm=[9.0, 11.0])),
            dict(height=dict(self.row["height"], bound_mm=True)),
            dict(captures={}),
        ):
            save(self.folder / "record.json", dict(self.row, **change))
            with self.assertRaises(ValueError):
                specimens.seal_panel(self.root)

    def test_duplicate_rays_and_private_error(self):
        arrays = specimens.camera.read_observation(self.folder / "initial.npz")
        arrays["center_mm"] += 1
        np.savez_compressed(self.folder / "repeat.npz", **arrays)
        with self.assertRaises(ValueError):
            specimens.seal_panel(self.root)
        self.addCleanup(os.umask, os.umask(0o077))
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertRaises(SystemExit):
            cli.main(["seal", str(self.root)])
        self.assertNotIn(str(self.root), output.getvalue())
        self.assertNotIn("private-test", output.getvalue())

    def test_symlink_and_modified_roster(self):
        log = self.folder / "interior.log"
        target = self.root.parent / "external"
        log.rename(target)
        log.symlink_to(target)
        with self.assertRaises(ValueError):
            specimens.seal_panel(self.root)
        log.unlink()
        target.rename(log)
        roster = specimens.read(self.root, "roster.json")
        roster["enrolled"][0]["project"] = "other"
        save(self.root / "roster.json", roster)
        with self.assertRaises(ValueError):
            specimens.seal_panel(self.root)

    def test_confirmation_bound_to_pilot_policy_count_groups_and_rays(self):
        specimens.seal_panel(self.root)
        plan = self.root.parent / "plan"
        plan.mkdir()
        kwargs = dict(prior=self.root, plan=plan)
        confirmed = self.root.parent / "confirmation"
        prepare(confirmed, "c", confirmation=True)
        save(plan / "evidence.json", dict(required=2))
        with self.assertRaises(ValueError):
            specimens.register(confirmed, **kwargs)
        save(plan / "evidence.json", dict(required=1))
        overlap = self.root.parent / "overlap"
        prepare(overlap, "Ｐ-", confirmation=True)
        with self.assertRaises(ValueError):
            specimens.register(overlap, **kwargs)
        specimens.register(confirmed, **kwargs)
        record(confirmed, "c")
        with self.assertRaises(ValueError):
            specimens.seal_panel(confirmed, **kwargs)
        record(confirmed, "c", 10)
        specimens.seal_panel(confirmed, **kwargs)
        specimens.load_panel(confirmed, **kwargs)
        save(plan / "evidence.json", dict(required=1, changed=True))
        with self.assertRaises(ValueError):
            specimens.load_panel(confirmed, **kwargs)

    def test_pilot_cli_replays_existing_output_and_detects_changed_policy(self):
        from formacad.eval import specimen_study

        self.addCleanup(os.umask, os.umask(0o077))
        panel = self.root.parent / "fixture"
        plan = self.root.parent / "plan"
        specimens.prepare(panel)
        roster = specimens.read(panel, "roster.json")
        roster["independent_new_groups_checked"] = True
        for i, row in enumerate(roster["enrolled"]):
            row.update(
                creator=f"writer{i}", project=f"project{i}", specimen=f"item{i}", family=str(i % 2)
            )
        save(panel / "roster.json", roster)
        specimens.register(panel)
        for i in range(12):
            record(panel, str(i), i / 100, slot=i + 1)
        specimens.seal_panel(panel)

        def run(*flags):
            output = StringIO()
            with (
                patch("sys.argv", ["study", "pilot", str(panel), str(plan), *flags]),
                redirect_stdout(output),
                redirect_stderr(output),
            ):
                specimen_study.main()
            return json.loads(output.getvalue())

        original = run()
        self.assertEqual(original["paired_reference_available"], 12)
        self.assertGreater(original["required"], 0)
        self.assertEqual(run("--verify"), original)
        evidence = specimens.read(plan, "evidence.json")
        evidence["protocol"] = "changed"
        save(plan / "evidence.json", evidence)
        with self.assertRaises(SystemExit):
            run("--verify")
