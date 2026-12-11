"""Small synthetic transfers. No model execution and no external files."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import check_regeneration as check


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def capture(path, offset=0.0, sensor=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        target=np.full((1, 3, 3), float(offset)),
        sensor=np.array([sensor]),
        metadata=json.dumps(dict(panel="dev", group="")),
    )


class Regeneration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.incoming = self.root / "incoming"
        self.other = self.root / "alternate"
        self.local = {}
        self.remote = {}
        for i in range(2):
            key = f"dev-{i:04d}"
            name = key + ".npz"
            a = self.root / "panel" / name
            b = self.other / name
            capture(a)
            capture(b, i * 1e-11)
            self.local[key] = check.study.common.digest(a)
            self.remote[key] = check.study.common.digest(b)
        plan = patch.object(check.study.panel, "plan", return_value=[("dev", 0), ("dev", 1)])
        plan.start()
        self.addCleanup(plan.stop)
        write(self.root / "dev.json", self.local)
        hashes = self.root / "hashes"
        hashes.write_text("".join(f"{digest} {key}.npz\n" for key, digest in self.remote.items()))
        check.verify(self.root, "dev", hashes, self.other)

    def transfer(self, replay=False):
        self.label = "base5900" if replay else "trial"
        self.src = self.incoming / self.label
        self.dst = self.root / "scores" / self.label
        self.receipt = dict(
            label=self.label,
            split="dev",
            panel=check.binding(self.local),
            policy=check.study.EMPTY,
            arm="P2",
            weights="local",
        )
        self.reservation = self.root / "reservations" / (self.label + "-dev.json")
        write(self.reservation, self.receipt)
        record = patch.object(check.study, "record", return_value=self.receipt)
        record.start()
        self.addCleanup(record.stop)
        if replay:
            write(self.src / "dev.policy", check.study.EMPTY)
        else:
            write(self.src / "dev.binding", dict(self.receipt, panel=check.binding(self.remote)))
        for key, digest in self.remote.items():
            (self.src / (key + ".claim")).write_text(digest)
            write(self.src / (key + ".draft"), dict(sha=digest, passes=[None, None]))
            write(
                self.src / "screen" / (key + ".json"),
                dict(
                    panel="dev",
                    group="",
                    sha=digest,
                    decoded=None,
                    passes=[{}, {}],
                    raw={},
                    inference_seconds=0.1,
                ),
            )
            if replay:
                write(self.dst / (key + ".draft"), dict(sha=self.local[key], passes=[None, None]))
                (self.dst / (key + ".claim")).write_text(self.local[key])

    def merge(self):
        return check.merge(self.root, "dev", self.label, self.incoming, self.other)

    def test_merge_and_recount_are_idempotent(self):
        self.transfer()
        self.assertEqual(self.merge(), 2)
        self.assertEqual(self.merge(), 2)
        self.assertEqual(check.read(self.dst / "dev.summary")["counts"]["raw"]["dev"]["n"], 2)
        self.assertEqual(check.read(self.dst / "dev-0001.draft")["sha"], self.local["dev-0001"])
        self.assertEqual(check.read(self.src / "dev-0001.draft")["sha"], self.remote["dev-0001"])

    def test_bad_second_claim_publishes_neither(self):
        self.transfer()
        (self.src / "dev-0001.claim").write_text("wrong")
        with self.assertRaises(ValueError):
            self.merge()
        self.assertFalse((self.dst / "dev-0000.claim").exists())

    def test_local_receipt_required_even_with_worker_binding(self):
        self.transfer()
        write(self.reservation, dict(self.receipt, weights="changed"))
        with self.assertRaises(ValueError):
            self.merge()
        self.reservation.unlink()
        with self.assertRaises(FileNotFoundError):
            self.merge()

    def test_replay_preserves_local_timing_and_rejects_conflicting_score(self):
        self.transfer(True)
        path = self.dst / "screen/dev-0000.json"
        row = check.read(self.src / "screen/dev-0000.json")
        write(path, dict(row, inference_seconds=2.0))
        self.merge()
        self.assertEqual(check.read(path)["inference_seconds"], 2.0)
        write(path, dict(row, raw={"exact": 1}))
        with self.assertRaises(ValueError):
            self.merge()

    def test_replay_requires_identical_predictions_and_policy(self):
        self.transfer(True)
        path = self.src / "dev.policy"
        write(path, {})
        with self.assertRaises(ValueError):
            self.merge()
        write(path, check.study.EMPTY)
        write(
            self.dst / "dev-0001.draft",
            dict(sha=self.local["dev-0001"], passes=[[["move", 1, 2, 3]], None]),
        )
        with self.assertRaises(ValueError):
            self.merge()

    def test_recheck_alternate_and_bound_both_digests(self):
        self.transfer()
        path = self.other / "dev-0001.npz"
        for offset, sensor in ((1.1e-10, 1.0), (0.0, 2.0)):
            capture(path, offset, sensor)
            with self.assertRaises(ValueError):
                check.compare(self.root / "panel" / path.name, path)
            with self.assertRaises(ValueError):
                self.merge()
        capture(path, 1e-11)
        eq = self.root / "dev.equivalence"
        write(eq, dict(check.read(eq), remote="changed"))
        with self.assertRaises(ValueError):
            self.merge()
