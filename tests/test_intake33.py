from hashlib import sha1
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadbench import benchmark23, intake32, intake33 as m
from tests.test_intake29 import tetra
from tests.test_intake32 import review as git_review


def review(raw, role="evaluation_only"):
    values = dict(
        Artist='<a href="/wiki/User:Other_Name">Artist</a>',
        Credit="Own work",
        LicenseShortName="CC BY-SA 4.0",
        LicenseUrl="https://creativecommons.org/licenses/by-sa/4.0",
        Attribution="Studio",
        Restrictions="",
    )
    image = dict(
        url="https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.stl",
        descriptionurl="https://commons.wikimedia.org/wiki/File:Example.stl",
        size=len(raw),
        sha1=sha1(raw).hexdigest(),
        timestamp="2026-01-01T00:00:00Z",
        extmetadata={k: dict(value=v) for k, v in values.items()},
    )
    return dict(
        approved=True,
        rights_checked=True,
        aliases=[],
        role=role,
        retrieved_utc="2026-01-01T00:00:00Z",
        sha256=m.o.digest(raw),
        page=dict(ns=6, pageid=123, lastrevid=456, title="File:Example.stl", imageinfo=[image]),
    )


class CommonsIntake(unittest.TestCase):
    def test_review(self):
        raw = tetra([1, 2, 3])

        def parse(r, role="evaluation_only"):
            return m.metadata(json.dumps(r).encode(), raw, role)

        row = parse(review(raw))
        self.assertEqual(row["split"], "test")
        self.assertTrue(row["rights"]["share_alike"])
        self.assertEqual(row["rights"]["weight_release"], "deny")
        self.assertIn(("credit", "othername"), m.catalog26.aliases(row))
        self.assertIn("Studio", m.credits(row))
        for change in (
            dict(approved=1),
            dict(rights_checked=False),
            dict(role="training"),
            dict(sha256="0" * 64),
            dict(conversion="unknown"),
        ):
            with self.assertRaises(ValueError):
                parse(review(raw) | change)
        for key in ("LicenseShortName", "LicenseUrl", "Restrictions", "Credit"):
            r = review(raw)
            r["page"]["imageinfo"][0]["extmetadata"][key]["value"] = "conflict"
            with self.assertRaises(ValueError):
                parse(r)
        for key in ("url", "descriptionurl", "sha1"):
            r = review(raw)
            r["page"]["imageinfo"][0][key] = "invalid"
            with self.assertRaises(ValueError):
                parse(r)

    def test_freeze_and_replay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = tetra([1, 2, 6])
            prior = review(tetra([1, 1, 1]), "training")
            row = m.metadata(json.dumps(prior).encode(), tetra([1, 1, 1]), "training")
            row.update(
                asset_id="other",
                project_id="other",
                source="https://example.org/",
                creator_credit="other",
                family_id="other",
                creator_id="other",
            )
            row["evidence"]["aliases"] = []
            (p / "mesh").mkdir()
            (p / row["path"]).write_bytes(tetra([1, 1, 1]))
            (p / "inventory.jsonl").write_text(json.dumps(row) + "\n")
            m.o.build(p / "inventory.jsonl", p / "bounded")
            root = p / "incoming"
            root.mkdir()
            (root / "123.stl").write_bytes(raw)
            for name, mode in (("standard", {}), ("dense", dict(conversion="bounded27"))):
                (root / "123.json").write_text(json.dumps(review(raw) | mode))
                target = p / name
                run_args = root, "evaluation_only", [p / "bounded"], target
                self.assertEqual(m.run(*run_args), 1)
                self.assertEqual(len(benchmark23.release(target)), 1)
                self.assertEqual(m.run(*run_args, verify=True), 1)
            (p / "standard/CREDITS.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "replay"):
                m.run(root, "evaluation_only", [p / "bounded"], p / "standard", verify=True)
            with self.assertRaisesRegex(ValueError, "no eligible"):
                m.run(root, "evaluation_only", [p / "standard/bounded"], p / "blocked")

    def test_pinned_git_policy(self):
        raw = tetra([1, 2, 3])
        r = git_review(raw)
        r["repo"] = "Fixture/example"
        r["license_entry"]["path"] = "license.txt"
        r["attribution"] = "Author credit"
        policy = dict(
            publishers={"Fixture": "evaluation_only"},
            licenses={m.o.digest(b"fixture"): "CC BY 4.0"},
        )

        def parse(value):
            return intake32.metadata(
                json.dumps(r).encode(), raw, b"fixture", "evaluation_only", policy=value
            )

        row = parse(policy)
        self.assertIn("Author credit", row["creator_credit"])
        self.assertIn("policy_sha256", row["evidence"])
        for bad in (
            None,
            policy | dict(publishers={"Fixture": "training"}),
            policy | dict(publishers={"vorondesign": "training"}),
            policy | dict(licenses={}),
            policy | dict(licenses={"bad": "unknown"}),
        ):
            with self.assertRaises(ValueError):
                parse(bad)
