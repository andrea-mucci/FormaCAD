import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formacad.cli import review_edit
from formacad.eval import spatial_edit, supplied_edit
from formacad.inspect import edit_measurements


class EditMeasurements(unittest.TestCase):
    def setUp(self):
        self.source = spatial_edit.fixture("compound", 0)
        self.camera = spatial_edit.capture(self.source, 4771000)
        self.change, _ = spatial_edit.intent(self.source, 0)
        self.preview = review_edit.spatial_proposal(self.source, self.change, self.camera)
        self.digest = self.preview["spatial"]["camera_sha256"]
        self.packet = supplied_edit.simulated(self.source, self.digest, 21)

    def test_all_occurrences_and_bounded_intervals(self):
        check = review_edit.measured_proposal
        empty = edit_measurements.template(self.source, self.digest)
        with self.assertRaises(ValueError):
            check(self.preview, empty, 0.1)
        key = "groups.pair.1.counterbore.depth"
        self.packet["measurements_mm"][key] = dict(value=3.07, bound=0.03)
        self.assertFalse(check(self.preview, self.packet, 0.1)["approved"])
        for value, bound in [(3.071, 0.03), (3, 0), (3, True), (float("nan"), 0.01), (3, -1)]:
            packet = copy.deepcopy(self.packet)
            packet["measurements_mm"][key] = dict(value=value, bound=bound)
            with self.assertRaises(ValueError):
                check(self.preview, packet, 0.1)
        for patch in (
            dict(camera_sha256="a" * 64),
            dict(independent_same_specimen=1),
            dict(record_sha256="bad"),
            dict(observed={}),
            dict(extra=1),
        ):
            with self.assertRaises(ValueError):
                check(self.preview, dict(self.packet, **patch), 0.1)
        del self.packet["measurements_mm"][key]
        with self.assertRaises(ValueError):
            check(self.preview, self.packet, 0.1)

    def test_record_and_reply_binding_through_step(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, change, camera, packet, record, reply = [
                root / key
                for key in ("source", "change", "camera.npz", "packet", "instrument", "reply")
            ]
            source.write_text(json.dumps(self.source))
            change.write_text(json.dumps(self.change))
            np.savez(camera, **self.camera)
            record.write_bytes(b"synthetic instrument record")
            self.packet["record_sha256"] = hashlib.sha256(record.read_bytes()).hexdigest()
            packet.write_text(json.dumps(self.packet))
            options = dict(
                observation=camera, measurements=packet, record=record, source_tolerance_mm=0.1
            )
            review_edit.run(source, change, root / "first", **options)
            preview = review_edit.read(root / "first/review/preview.json")
            reply.write_text(
                json.dumps(dict(preview_sha256=preview["preview_sha256"], export_for_review=True))
            )
            for patch in (
                dict(source_tolerance_mm=0.11),
                dict(measurements=None),
                dict(record=None),
                dict(source_tolerance_mm=None),
                dict(observation=None),
                dict(source_tolerance_mm=None, measurements=None, record=None),
            ):
                with self.assertRaises(ValueError):
                    review_edit.run(
                        source, change, root / "blocked", reply, **dict(options, **patch)
                    )
            changed = copy.deepcopy(self.packet)
            changed["measurements_mm"]["width"]["value"] += 0.001
            packet.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                review_edit.run(source, change, root / "blocked", reply, **options)
            packet.write_text(json.dumps(self.packet))
            result = review_edit.run(source, change, root / "second", reply, **options)
            self.assertTrue(result["exported_for_review"])
            self.assertFalse(result["approved"])
            self.assertTrue((root / "second/review/draft/verification.json").exists())
            record.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                review_edit.run(source, change, root / "blocked", reply, **options)
            self.assertFalse((root / "blocked").exists())

    def test_combined_screen_binds_fixture_and_measurements_to_export(self):
        from formacad.data.opposing import camera_digest
        from formacad.inspect import fiducials

        with TemporaryDirectory() as temp:
            root = Path(temp)

            def save(key, value):
                path = root / key
                path.write_text(json.dumps(value))
                return path

            first = copy.deepcopy(self.camera)
            first["mask"][2, 25:35] = False
            first["depth_mm"][2, 25:35] = 0
            np.savez(root / "first.npz", **first)
            np.savez(root / "repeat.npz", **self.camera)
            markers = (100 * fiducials.CORNERS + self.camera["center_mm"]).tolist()
            fixture = dict(
                schema=fiducials.SCHEMA,
                initial_sha256=camera_digest(first),
                replacement_sha256=self.digest,
                **{k: markers for k in fiducials.FIELDS},
            )
            record = save("record", {})
            self.packet["record_sha256"] = hashlib.sha256(record.read_bytes()).hexdigest()
            options = dict(
                source=save("source", self.source),
                request=save("change", self.change),
                observation=root / "repeat.npz",
                initial=root / "first.npz",
                fixture=save("fixture", fixture),
                repeat_side="positive",
                measurements=save("packet", self.packet),
                record=record,
                source_tolerance_mm=0.1,
            )
            review_edit.run(output=root / "preview", **options)
            preview = review_edit.read(root / "preview/review/preview.json")
            reply = save(
                "reply", dict(preview_sha256=preview["preview_sha256"], export_for_review=True)
            )
            self.assertFalse(
                review_edit.run(output=root / "export", reply=reply, **options)["approved"]
            )
            for patch in (
                dict(initial=None, fixture=None, repeat_side=None),
                dict(repeat_side="negative"),
                dict(fixture=None),
            ):
                with self.assertRaises(ValueError):
                    review_edit.run(output=root / "blocked", reply=reply, **dict(options, **patch))
            save("fixture", dict(fixture, replacement_mm=(np.array(markers) + 0.001).tolist()))
            with self.assertRaises(ValueError):
                review_edit.run(output=root / "blocked", reply=reply, **options)
