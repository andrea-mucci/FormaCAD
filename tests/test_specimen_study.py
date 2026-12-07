import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formacad.data import camera, specimens
from formacad.eval import mixed_review, spacer_transfer, specimen_study as study
from formacad.inspect import source_checks, reconstruct


class Transfer(unittest.TestCase):
    def test_power_and_paired_limits(self):
        self.assertEqual(study.CONDITIONS, specimens.CONDITIONS)
        self.assertEqual(study.plan(32, 32)["required"], 786)
        self.assertGreaterEqual(study.plan(0, 12)["power"], 0.8)
        with self.assertRaises(ValueError):
            study.plan(0, 11)
        ties = study.paired(0, 0, 100)
        self.assertEqual(ties["p"], 1)
        self.assertLess(ties["interval95"][0], 0)
        self.assertFalse(ties["useful"])
        self.assertTrue(study.paired(80, 1, 100)["useful"])

    def test_missing_is_failure_and_groups_never_repeat(self):
        row = spacer_transfer.example(54001001, pilot=False)
        other = dict(row, creator=2, family=0, height_mm=None)
        row["captures"]["repeat"] = None
        evidence, result = study.evaluate([row, other], pilot=False, required=2)
        self.assertEqual(result["missing_reference"], 1)
        self.assertEqual(set(result["both"].values()), {0})
        self.assertEqual(result["conditions"]["repeat"]["planes"]["coverage"], 0)
        self.assertEqual(len(evidence["rows"]), 2)
        for rows, n in (([row, other], 3), ([row, other, row], 3)):
            with self.assertRaises(ValueError):
                study.evaluate(rows, pilot=False, required=n)

    def test_uninformative_physical_pilot_cannot_start_confirmation(self):
        panel = [
            dict(
                creator=i,
                family=i % 2,
                split="pilot",
                evidence_sha256="fixture",
                captures=dict.fromkeys(study.CONDITIONS),
                height_mm=None,
                uncertainty_mm=None,
                interior=None,
            )
            for i in range(12)
        ]
        evidence, result = study.physical(panel, pilot=True)
        self.assertIsNone(evidence["required"])
        self.assertIsNone(result["required"])
        self.assertEqual(result["missing_reference"], 12)
        self.assertEqual(result["missing_interior"], 12)

    def test_interval_boundary_and_common_bias(self):
        self.assertEqual(source_checks.discrepancy(20, 20.4, 0.1, 0.5), 0.5)
        for reading, bound in ((20.401, 0.1), (True, 0.1), (20, 0), (20, float("nan"))):
            with self.assertRaises(ValueError):
                source_checks.discrepancy(20, reading, bound, 0.5)
        row = spacer_transfer.example(54001000, pilot=False)
        result = study.score(row)["results"]["bias"]["reviewed"]
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            source_checks.discrepancy(result["value"], row["height_mm"], 0.05, 0.5)

    def test_measured_confirmation_expires(self):
        _, obs, request = mixed_review.example("pedestal", 0, 8230000)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / "capture.npz", **obs)
            (root / "request").write_text(json.dumps(request))
            args = (root / "capture.npz", root / "request")
            log = root / "height.log"
            log.write_bytes(b"test fixture")
            packet = dict(
                schema="formacad.height-check.v1",
                camera_sha256=camera.camera_digest(obs),
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                independent_same_specimen=True,
                reading_mm=reconstruct.preview(obs, request)["source"]["height"],
                bound_mm=0.1,
                tolerance_mm=0.5,
            )
            record = root / "height.json"
            record.write_text(json.dumps(packet))
            reconstruct.run(*args, root / "first", height_evidence=root)
            preview = json.loads((root / "first/review/preview.json").read_text())
            self.assertFalse(preview["independent_height"]["record_authenticated"])
            reply = root / "reply"
            reply.write_text(
                json.dumps(dict(preview_sha256=preview["preview_sha256"], export_for_review=True))
            )
            with self.assertRaises(ValueError):
                reconstruct.run(*args, root / "missing", reply)
            status = reconstruct.run(*args, root / "second", reply, height_evidence=root)
            self.assertTrue(status["exported_for_review"])
            self.assertFalse(status["approved"])
            record.write_text(json.dumps(dict(packet, bound_mm=0.2)))
            with self.assertRaises(ValueError):
                reconstruct.run(*args, root / "changed", reply, height_evidence=root)
            log.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                reconstruct.run(*args, root / "bad", height_evidence=root)

    def test_interior_counts_include_linked_cuts_and_reject_sealed_conflicts(self):
        from formacad.kernel import compound_stock

        self.assertEqual(
            source_checks.counts(compound_stock.example(1)),
            dict(blind=1, through=2, shoulders=2, sealed=0),
        )
        _, obs, request = mixed_review.example("pedestal", 0, 8230000)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / "capture.npz", **obs)
            (root / "request").write_text(json.dumps(request))
            log = b"independent inspection fixture"
            (root / "interior.log").write_bytes(log)
            counts = dict(blind=0, through=0, shoulders=0, sealed=0)
            packet = dict(
                schema="formacad.interior-check.v1",
                camera_sha256=camera.camera_digest(obs),
                independent_same_specimen=True,
                method="ct",
                detection_limit_mm=0.2,
                required_limit_mm=0.25,
                log_sha256=hashlib.sha256(log).hexdigest(),
                observed=counts,
            )
            record = root / "interior.json"
            args = (root / "capture.npz", root / "request")
            for changed in (
                dict(observed=dict(counts, sealed=1)),
                dict(observed=dict(counts, through=1)),
                dict(observed=dict(counts, blind=False)),
                dict(detection_limit_mm=0.3),
                dict(camera_sha256="stale"),
                dict(method="outside"),
            ):
                record.write_text(json.dumps(dict(packet, **changed)))
                with self.assertRaises(ValueError):
                    reconstruct.run(*args, root / "invalid", interior_evidence=root)
            record.write_text(json.dumps(packet))
            reconstruct.run(*args, root / "valid", interior_evidence=root)
            preview = json.loads((root / "valid/review/preview.json").read_text())
            self.assertTrue(preview["independent_interior"]["counts_only"])
            self.assertFalse(preview["approved"])
            reply = root / "reply"
            reply.write_text(
                json.dumps(dict(preview_sha256=preview["preview_sha256"], export_for_review=True))
            )
            with self.assertRaises(ValueError):
                reconstruct.run(*args, root / "dropped", reply)
