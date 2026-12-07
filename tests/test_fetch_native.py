from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formacad.cli import fetch_native as replay


def digest(data):
    return sha256(data).hexdigest()


def example():
    revision = "a" * 40
    return dict(
        project="demo/parts",
        revision=revision,
        source_url=f"https://raw.githubusercontent.com/demo/parts/{revision}/a%20part.FCStd",
        approved=True,
        path="parts/model.FCStd",
        sha256=digest(b"sample"),
        license="CC-BY-4.0",
        license_path="terms.html",
        license_sha256=digest(b"terms"),
    )


class Fetch(unittest.TestCase):
    def test_exact_replay_and_partial_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "input.json"
            data = json.dumps([example()]).encode()
            manifest.write_bytes(data)
            with patch.object(replay, "download", side_effect=[b"sample", b"terms"]) as get:
                self.assertEqual(
                    replay.fetch(manifest, digest(data), root / "ok"),
                    {"reviewed": 1, "verified_files": 2},
                )
                self.assertEqual(
                    get.call_args.args[0], "https://creativecommons.org/licenses/by/4.0/legalcode.en"
                )
            self.assertEqual((root / "ok/sources.json").read_bytes(), data)
            self.assertEqual((root / "ok/parts/model.FCStd").read_bytes(), b"sample")
            with patch.object(replay, "download", side_effect=[b"sample", b"changed"]):
                with self.assertRaises(ValueError):
                    replay.fetch(manifest, digest(data), root / "partial")
            self.assertFalse((root / "partial/sources.json").exists())
            with self.assertRaises(ValueError):
                replay.fetch(manifest, digest(b"other"), root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_reject_unsafe_or_ambiguous_bindings(self):
        row = example()
        for change in (
            dict(approved=1),
            dict(revision="main"),
            dict(path="../escape.FCStd"),
            dict(license_path="/outside.html"),
            dict(source_url=row["source_url"].replace("githubusercontent.com", "example.org")),
            dict(source_url=row["source_url"].replace("a%20part", "%2e%2e/a")),
            dict(sha256=digest(b"different")),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.plan([row, dict(row, **change)])
        with self.assertRaises(ValueError):
            replay.NoRedirect().redirect_request()
