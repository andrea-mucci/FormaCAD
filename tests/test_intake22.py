import hashlib
import json
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import intake22 as i, organic16_demo as demo


def fixture(root):
    key = "commons-1"
    r = demo.fixture(root, key, demo.pod(4), fmt="binary")
    raw = (root / r["path"]).read_bytes()
    (root / "mesh").mkdir()
    (root / r["path"]).rename(root / "mesh" / r["path"])
    label, url = i.LICENSES["CC0"]
    r.update(
        project_id="commons-page-1",
        project_title="Synthetic",
        intended_use="training",
        path="mesh/" + key + ".stl",
        source=i.SITE + "wiki/File:fixture.stl",
        changes="Generated test fixture",
    )
    r["rights"].update(license=label, license_url=url, redistribution="deny", weight_release="deny")
    e = r["evidence"] = dict(
        creator=r["creator_credit"],
        credit="Synthetic",
        attribution="",
        source=r["source"],
        source_sha256=r["sha256"],
        source_sha1=hashlib.sha1(raw).hexdigest(),
        source_timestamp="2000-01-01",
        revision_url=i.SITE + "w/index.php?oldid=1",
        download="https://upload.wikimedia.org/wikipedia/commons/fixture.stl",
    )
    fields = dict(Artist=e["creator"], Credit=e["credit"], LicenseShortName="CC0", LicenseUrl=url)
    image = dict(
        descriptionurl=r["source"],
        url=e["download"],
        timestamp=e["source_timestamp"],
        sha1=e["source_sha1"],
        size=len(raw),
        extmetadata={k: dict(value=v) for k, v in fields.items()},
    )
    return r, dict(pageid=1, lastrevid=1, imageinfo=[image])


class Intake(unittest.TestCase):
    def test_revision_and_restrictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            r, page = fixture(root)
            i.checked_bytes(root, r, page)
            with self.assertRaises(ValueError):
                i.permission(dict(r, intended_use="evaluation_only"), page)
            with self.assertRaises(ValueError):
                i.permission(r, dict(page, lastrevid=2))
            with self.assertRaises(ValueError):
                i.permission(dict(r, creator_credit="Other"), page)
            image = page["imageinfo"][0]
            url = image["extmetadata"]["LicenseUrl"]
            url["value"] = url["value"].replace("https:", "http:") + "deed.en"
            i.checked_bytes(root, r, page)
            url["value"] += "/different"
            with self.assertRaises(ValueError):
                i.permission(r, page)
            url["value"] = r["rights"]["license_url"]
            image["size"] += 1
            with self.assertRaises(ValueError):
                i.checked_bytes(root, r, page)
            image["extmetadata"]["Restrictions"] = dict(value="restricted")
            with self.assertRaises(ValueError):
                i.permission(r, page)

    def test_overlap(self):
        self.assertEqual(i.credit("Café A."), i.credit("Cafe-a"))
        x = np.ones(52)
        self.assertTrue(i.near(x, [x + 0.001]))
        self.assertFalse(i.near(x, [x + 0.1]))

    def test_batch_and_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row, page = fixture(root)
            demo.manifest(root, [row])
            i.o.write(root / "historical-evidence.json", {row["asset_id"]: page})
            d = root / "old"
            d.mkdir()
            (d / "index.jsonl").write_text("")
            old = demo.fixture(root, "old", demo.pod(5))
            old.update(
                source="prior",
                creator_id="prior",
                creator_credit="prior",
                intended_use="evaluation_only",
            )
            buf = io.BytesIO()
            np.savez(buf, points_mm=np.random.default_rng(1).normal(size=(2048, 3)) * [10, 1, 1])
            item = dict(provenance=old, mesh=dict(normalized_sha256="old"))
            with patch.object(i.transfer18, "records", return_value=[(item, buf.getvalue())]):
                self.assertEqual(i.prepare(root, [d], root / "out"), 1)
                train = root / "out/train"
                self.assertEqual(i.load(train)[0].shape[0], 1)
                self.assertEqual(
                    json.loads((train / "manifest.json").read_text())["new"], [row["asset_id"]]
                )
                (train / "train.npz").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    i.load(train)
                old["source"] = row["source"]
                with self.assertRaises(ValueError):
                    i.prepare(root, [d], root / "blocked")
                self.assertFalse((root / "blocked").exists())
