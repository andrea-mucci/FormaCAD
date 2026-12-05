import unittest
import numpy as np
from cadbench import thingi_source as t


class Source(unittest.TestCase):
    def test_protection(self):
        def row(k):
            return dict(
                project_id=k,
                family_id=k,
                source=k,
                sha256=k,
                parent_asset_ids=[],
                creator_id=k,
                creator_credit=k,
            )

        rows = {k: row(k) for k in "abcdefgh"}
        prior = {"a": rows.pop("a")}
        rows["b"]["project_id"] = "a"
        rows["c"]["creator_credit"] = "A"
        rows["d"]["family_id"] = "c"
        fp = {k: k for k in "abcdefgh"}
        fp["e"] = "a"
        fp["h"] = "g"
        sig = {k: np.full(52, i + 1.0) for i, k in enumerate("abcdefgh")}
        sig["f"] = sig["a"].copy()
        self.assertEqual(t.screen(prior, rows, fp, sig)[0], ["g"])

    def test_permissions(self):
        label = "Creative Commons - Attribution"
        source = "https://www.thingiverse.com/thing:1"
        digest = "a" * 64
        rights = dict(
            license=label,
            evidence_id="example",
            acquisition="allow",
            local_training="allow",
            redistribution="deny",
            commercial_use="unknown",
            weight_release="deny",
        )
        evidence = dict(
            project_license=label,
            file_license=label,
            source_file_id="2",
            source_project_id="1",
            creator="example",
            source=source,
            dataset_revision=t.REVISION,
            download=f"{t.DATASET}/resolve/{t.REVISION}/raw_meshes/2.stl",
            source_sha256=digest,
        )
        row = dict(
            schema=t.o.SCHEMA,
            status="reviewed",
            intended_use="training",
            split="train",
            parent_asset_ids=[],
            rights=rights,
            evidence=evidence,
            sha256=digest,
            creator_credit="example",
            source=source,
            revision=t.REVISION,
            project_id="thingiverse-1",
            family_id="f",
            component_id="part",
            creator_id="example",
            unit_evidence="assumed",
            units="mm",
            retrieved_utc="2025-01-01T00:00:00Z",
        )
        archive = dict(
            file={"License": label, "ID": "2", "Thing ID": "1"},
            project={"Author": "example", "License": label, "Thing ID": "1"},
            lfs={"oid": digest},
        )
        t.permission(row, archive)
        for change in [
            dict(intended_use="evaluation_only"),
            dict(split="test"),
            dict(creator_credit="different"),
            dict(sha256="b" * 64),
            dict(rights=dict(rights, local_training="deny")),
            dict(evidence=dict(evidence, file_license="unknown")),
        ]:
            with self.assertRaises(ValueError):
                t.permission(dict(row, **change), archive)
