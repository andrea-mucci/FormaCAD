import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadbench import intake42 as m
from tests.test_intake32 import evidence, review, tetra


class NoticeScope(unittest.TestCase):
    def test_ancestry_and_sidecars(self):
        expected = [
            ".reuse/dep5",
            "LICENSE",
            "LICENSES/MIT.txt",
            "REUSE.toml",
            "ReadMe.md",
            "a/COPYING",
            "a/b/CrEdIts.txt",
            "a/b/mesh.stl.license",
        ]
        unrelated = ["b/LICENSE", "a/b/deeper/LICENSE", "a/b/other.stl.license", "Reader"]
        self.assertEqual(
            list(m.relevant("a/b/mesh.stl", unrelated + expected[::-1])), sorted(expected)
        )

    def test_lfs_requires_both_pinned_pointer_and_payload(self):
        raw = tetra([1, 2, 3])
        pointer = (
            "version https://git-lfs.github.com/spec/v1\n"
            f"oid sha256:{m.o.digest(raw)}\nsize {len(raw)}\n"
        )
        r = review(pointer.encode()) | dict(lfs_pointer=pointer, sha256=m.o.digest(raw))
        policy = dict(
            publishers={"VoronDesign": "evaluation_only"},
            licenses={m.o.digest(b"fixture"): "CC BY 4.0"},
        )

        def parse(fields, payload=raw):
            return m.intake32.metadata(
                json.dumps(fields).encode(), payload, b"fixture", r["role"], policy=policy
            )

        self.assertEqual(parse(r)["sha256"], m.o.digest(raw))
        for bad in (
            None,
            pointer.rstrip(),
            pointer + "extra\n",
            pointer.replace("size ", "size 0"),
        ):
            with self.assertRaisesRegex(ValueError, "LFS"):
                parse(r | dict(lfs_pointer=bad))
        with self.assertRaisesRegex(ValueError, "LFS"):
            parse(r | dict(sha256=m.o.digest(raw + b"x")), raw + b"x")
        with self.assertRaisesRegex(ValueError, "blob mismatch"):
            parse(r | dict(asset=review(raw)["asset"]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            incoming = root / "incoming"
            incoming.mkdir()
            evidence(root, r)
            (root / r["repo"] / "LICENSE").write_bytes(b"fixture")
            (incoming / "part.stl").write_bytes(raw)
            (incoming / "part.json").write_text(json.dumps(r))
            (incoming / "part.license").write_bytes(b"fixture")
            prior = tetra([1, 1, 1])
            old = review(prior, "training") | dict(aliases=[])
            row = m.intake32.metadata(
                json.dumps(old).encode(), prior, b"fixture", "training", policy=policy
            )
            (root / "mesh").mkdir()
            (root / row["path"]).write_bytes(prior)
            inventory = root / "inventory.jsonl"
            inventory.write_text(json.dumps(row) + "\n")
            history = [root / "bounded"]
            m.o.build(inventory, history[0], creator_holdout=True)
            out = root / "out"
            self.assertEqual(
                m.intake32.freeze(incoming, r["role"], history, out, root, policy=policy), 1
            )
            self.assertEqual(m.intake32.verify(out, r["role"], history, root, policy=policy), 1)
            self.assertIn(parse(r)["asset_id"], m.receipt(out, root, policy, r["role"])["assets"])
        del r["lfs_pointer"]
        with self.assertRaisesRegex(ValueError, "blob mismatch"):
            parse(r)

    def test_release_binds_review_role_and_notice(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = tetra([1, 2, 3])
            r = review(raw)
            evidence(root, r)
            encoded = json.dumps(r).encode()
            policy = dict(
                publishers={"VoronDesign": "evaluation_only"},
                licenses={m.o.digest(b"fixture"): "CC BY 4.0"},
            )
            row = m.intake32.metadata(encoded, raw, b"fixture", r["role"], policy=policy)
            key = row["asset_id"]
            (root / "mesh").mkdir()
            (root / row["path"]).write_bytes(raw)
            (root / "inventory.jsonl").write_text(json.dumps(row) + "\n")
            reviews = root / "reviews"
            reviews.mkdir()
            (reviews / (key + ".json")).write_bytes(encoded)
            (reviews / (key + ".license")).write_bytes(b"fixture")
            notice = root / r["repo"] / "LICENSE"

            def replay(role=r["role"]):
                return m.receipt(root, root, policy, role)

            with self.assertRaisesRegex(ValueError, "missing or unsafe"):
                replay()
            notice.write_bytes(b"fixture")
            result = replay()
            self.assertEqual(result["assets"][key]["notices"], ["LICENSE"])
            self.assertEqual(result["notices"][r["repo"]]["LICENSE"], m.o.digest(b"fixture"))
            with self.assertRaises(ValueError):
                replay("training")
            notice.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                replay()
            notice.unlink()
            notice.symlink_to(reviews / (key + ".license"))
            with self.assertRaisesRegex(ValueError, "missing or unsafe"):
                replay()
            notice.unlink()
            notice.write_bytes(b"fixture")
            (reviews / (key + ".json")).write_bytes(encoded + b" ")
            with self.assertRaisesRegex(ValueError, "inventory"):
                replay()
