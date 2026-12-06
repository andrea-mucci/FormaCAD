from hashlib import sha1
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cadbench import benchmark23, intake32 as m
from tests.test_intake29 import tetra


def blob(name, raw):
    return dict(
        path=name,
        type="blob",
        mode="100644",
        size=len(raw),
        sha=sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
    )


def review(raw, role="evaluation_only"):
    owner = "VoronDesign" if role == "evaluation_only" else "prusa3d"
    return dict(
        approved=True,
        rights_checked=True,
        repo=owner + "/example",
        revision="a" * 40,
        role=role,
        asset=blob("parts/example 1.stl", raw),
        license_entry=blob("LICENSE", b"fixture"),
        sha256=m.o.digest(raw),
        aliases=["alias"],
        retrieved_utc="2026-01-01T00:00:00Z",
    )


def evidence(root, row):
    def tree(raw):
        return sha1(f"tree {len(raw)}\0".encode() + raw).hexdigest()

    asset, license_entry = row["asset"], row["license_entry"]
    sub = tree(b"100644 example 1.stl\0" + bytes.fromhex(asset["sha"]))
    root_sha = tree(
        b"100644 LICENSE\0"
        + bytes.fromhex(license_entry["sha"])
        + b"40000 parts\0"
        + bytes.fromhex(sub)
    )
    d = root / row["repo"]
    d.mkdir(parents=True)
    folder = dict(path="parts", type="tree", mode="040000", sha=sub)
    m.o.write(d / "tree.json", dict(tree=[asset, folder, license_entry], truncated=False))
    m.o.write(
        d / "commit.json",
        dict(
            sha=row["revision"],
            commit=dict(tree=dict(sha=root_sha)),
            html_url=f"https://github.com/{row['repo']}/commit/{row['revision']}",
        ),
    )


class PrinterIntake(unittest.TestCase):
    def setUp(self):
        ctx = patch.dict(m.LICENSES, {m.o.digest(b"fixture"): "test-only"})
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_review(self):
        raw = tetra([1, 2, 3])
        r = review(raw)

        def parse(fields):
            return m.metadata(json.dumps(r | fields).encode(), raw, b"fixture", "evaluation_only")

        row = parse({})
        self.assertIn("example%201.stl", row["source"])
        self.assertEqual(row["rights"]["weight_release"], "deny")
        for change in (
            dict(approved=1),
            dict(rights_checked=False),
            dict(revision="main"),
            dict(repo="prusa3d/example"),
            dict(asset=blob("../a.stl", raw)),
            dict(asset=blob("a.stl", raw + b"x")),
            dict(license_entry=blob("LICENSE", b"x")),
            dict(sha256="a" * 64),
        ):
            with self.assertRaises(ValueError):
                parse(change)

    def test_admission(self):
        raw = tetra([1, 2, 3])
        row = m.metadata(json.dumps(review(raw)).encode(), raw, b"fixture", "evaluation_only")
        desc = m.t.describe(row, raw)
        with self.assertRaisesRegex(ValueError, "historical"):
            m.admit(row, desc, {("credit", "alias")}, set(), [])
        with self.assertRaisesRegex(ValueError, "identity"):
            m.admit(row, desc, set(), {("project", row["project_id"])}, [])
        with self.assertRaisesRegex(ValueError, "similar"):
            m.admit(row, desc, set(), set(), [desc[1]])

    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = tetra([1, 1, 1])
            row = m.metadata(
                json.dumps(review(raw, "training")).encode(), raw, b"fixture", "training"
            )
            row["evidence"]["aliases"] = []
            (p / "mesh").mkdir()
            (p / row["path"]).write_bytes(raw)
            (p / "inventory.jsonl").write_text(json.dumps(row) + "\n")
            m.o.build(p / "inventory.jsonl", p / "bounded")
            incoming = p / "incoming"
            incoming.mkdir()
            raw = tetra([1, 2, 6])
            (incoming / "part.stl").write_bytes(raw)
            (incoming / "part.license").write_bytes(b"fixture")
            m.o.write(incoming / "part.json", review(raw))
            evidence(p, review(raw))
            out = p / "out"
            args = ("evaluation_only", [p / "bounded"])
            self.assertEqual(m.freeze(incoming, *args, out, p), 1)
            self.assertEqual(len(benchmark23.release(out)), 1)
            self.assertEqual(m.verify(out, *args, p), 1)
            with self.assertRaisesRegex(ValueError, "tree hash"):
                m.tree_hash([], "0" * 40)
            bad = review(raw)
            bad["asset"]["size"] += 1
            m.o.write(incoming / "part.json", bad)
            with self.assertRaisesRegex(ValueError, "outside pinned tree"):
                m.audit(incoming, p)
            next((out / "reviews").glob("*.license")).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "blob"):
                m.verify(out, *args, p)


if __name__ == "__main__":
    unittest.main()
