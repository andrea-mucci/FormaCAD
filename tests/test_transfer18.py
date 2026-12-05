import json
from pathlib import Path
import tempfile
import unittest
import torch
from cadbench import gallery18, transfer18, organic16 as o
from cadbench.learn18_model import Metric
from cadbench.organic16_demo import fixture, pod


class Transfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        rows = [fixture(self.root, k, pod(n), "test") for k, n in [("first", 3), ("second", 5)]]
        rows[0]["project_title"] = "</script><script>bad()</script>"
        manifest = self.root / "inventory.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
        o.build(manifest, self.data, samples=512)
        self.training = self.root / "training"
        self.training.mkdir()
        self.save(dict(train=[], holdout=[], normalized={}, accepted={}))

    def save(self, split):
        p = self.training
        o.write(p / "split.json", split)
        sha = o.digest((p / "split.json").read_bytes())
        torch.save(
            dict(
                schema="formacad.private.metric18.euclidean.v1",
                model=Metric().state_dict(),
                private=True,
                split_sha256=sha,
            ),
            p / "model.pt",
        )
        o.write(
            p / "summary.json",
            dict(split_sha256=sha, weights_sha256=o.digest((p / "model.pt").read_bytes())),
        )

    def test_render_and_compare(self):
        items = gallery18.collect(self.training, [self.data])
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0]["recipe"])
        page = self.root / "page.html"
        gallery18.render(items, page)
        self.assertNotIn("<script>bad()", page.read_text())
        result = transfer18.evaluate(self.training, [self.data])
        self.assertEqual(result["gallery"], 2)
        self.assertEqual(result["scores"]["learned"]["points_to_views"]["top5"], 2)
        next(self.data.rglob("*.npz")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            gallery18.collect(self.training, [self.data])

    def test_overlap_and_ledger(self):
        entry = json.loads((self.data / "index.jsonl").read_text().splitlines()[0])
        self.save(
            dict(
                train=["alias"], holdout=[], normalized={}, accepted={"alias": entry["provenance"]}
            )
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            transfer18.evaluate(self.training, [self.data])
        (self.training / "split.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact"):
            gallery18.collect(self.training, [self.data])
