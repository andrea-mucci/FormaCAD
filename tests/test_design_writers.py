"""Ephemeral protocol fixtures only. No human requests or study directories."""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, required
from scripts import design_writers as study


class CardTests(unittest.TestCase):
    def test_blind_cards_match_private_references(self):
        seen = set()
        faults = Counter()
        for i in range(40):
            batch = study.cards(f"{i:032x}", i)
            self.assertEqual(len(batch), 6)
            self.assertEqual({c.family for c in batch if c.target}, set(study.FAMILIES))
            for card in batch:
                seen.add(card.base.ops)
                html = card.render()
                self.assertIn(study._HEADINGS[card.family], html)
                self.assertEqual(card.target is None, card.group != "positive")
                self.assertEqual(card.omitted is not None, card.group == "missing")
                self.assertEqual(study._EXTRA[card.family] in html, card.group == "unsupported")
                if not card.target:
                    faults[card.group, card.family] += 1
                expected = set(required(card.base.ops)) - {card.omitted}
                self.assertEqual(html.count("<tr>"), len(expected))
                for op in card.base.ops:
                    for field, (label, _, _) in study._DIMENSIONS[op].items():
                        self.assertEqual(f">{label}</th>" in html, field in expected)
                        if field in expected:
                            value = card.base.values[field]
                            self.assertIn(f">{label}</th><td>{abs(value):g}", html)
                            if field == "twist":
                                sense = "counterclockwise" if value > 0 else "clockwise"
                                self.assertIn(f"° {sense}</td>", html)
                self.assertRegex(html, r"\d+\.\d{2}[1-9] mm")
        self.assertEqual(seen, set(ASSEMBLY_PROGRAMS))
        self.assertEqual(len(faults), 8)
        self.assertEqual(set(faults.values()), {10})


class StorageTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "study"
        self.path = self.root.parent / "private-file.json"
        with patch.object(study.secrets, "token_hex", side_effect=["0" * 32, "1" * 32]):
            study.export(self.root, 2)

    def form(self, number=1):
        return (self.root / f"form-{number:03}.html").read_text()

    def fixture(self, number=1):
        return dict(
            schema=study.SCHEMA,
            packet=re.search(r'packet:"([a-f0-9]+)"', self.form(number))[1],
            original_english=True,
            local_evaluation_only=True,
            answers=[f"UNIT_TEST_{number}_{i}" for i in range(6)],
        )

    def save(self, data):
        self.path.write_text(json.dumps(data))
        self.path.chmod(0o600)
        return self.path

    def test_offline_form_and_import(self):
        self.assertEqual(study.load(self.root), [])
        form = self.form()
        self.assertEqual(form.count("<textarea"), 6)
        self.assertEqual(form.count('required type="checkbox"'), 2)
        self.assertIn("default-src 'none'", form)
        self.assertIn("No training", form)
        for hidden in ("positive", "missing", "unsupported", "ops", "0" * 32, "checked>"):
            self.assertNotIn(hidden, form)
        self.assertNotEqual(form, self.form(2))
        for number in (1, 2):
            data = self.fixture(number)
            study.ingest(self.root, self.save(data))
            with self.assertRaises(FileExistsError):
                study.ingest(self.root, self.path)
        rows = study.load(self.root)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sorted(Counter(row[0] for row in rows).values()), [6, 6])
        actual = {text: (target, group, family) for _, text, target, group, family in rows}
        for index in (0, 1):
            batch = study.cards(str(index) * 32, index)
            for i, card in enumerate(batch):
                self.assertEqual(
                    actual[f"UNIT_TEST_{index + 1}_{i}"], (card.target, card.group, card.family)
                )
        for p in (self.root, *self.root.rglob("*")):
            self.assertEqual(p.stat().st_mode & 0o777, 0o700 if p.is_dir() else 0o600)
        with self.assertRaises(FileExistsError):
            study.export(self.root)

    def test_consent_and_format_rejected_before_storage(self):
        data = self.fixture()
        for update in (
            {"original_english": False},
            {"local_evaluation_only": False},
            {"local_evaluation_only": 1},
            {"schema": "unknown"},
            {"name": "UNIT_TEST"},
            {"packet": "../other"},
            {"answers": data["answers"][1:]},
            {"answers": ["same"] * 6},
            {"answers": []},
        ):
            with self.assertRaises(ValueError):
                study.ingest(self.root, self.save({**data, **update}))
        for invalid in ("", " ", "a@b", "www.test", "abc\x00", "\udfff", "a" * 2049, 1, None):
            data["answers"][0] = invalid
            with self.assertRaises(ValueError):
                study.ingest(self.root, self.save(data))
        self.path.write_text('{"local_evaluation_only":false,' + json.dumps(self.fixture())[1:])
        with self.assertRaises(ValueError):
            study.ingest(self.root, self.path)
        self.assertEqual(study.load(self.root), [])

    def test_storage_boundary_and_recheck(self):
        repo = self.root.parent / "other-repo"
        (repo / ".git").mkdir(parents=True)
        with self.assertRaises(ValueError):
            study.export(repo / "leak")
        self.assertFalse((repo / "leak").exists())
        data = self.fixture()
        self.save(data)
        linked = repo.parent / "linked"
        linked.symlink_to(self.path)
        with self.assertRaises(ValueError):
            study.ingest(self.root, linked)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            study.ingest(self.root, self.path)
        self.path.chmod(0o600)
        self.path.rename(repo / "response")
        with self.assertRaises(ValueError):
            study.ingest(self.root, repo / "response")
        study.ingest(self.root, self.save(data))
        stored = next((self.root / "responses").iterdir())
        stored.chmod(0o640)
        with self.assertRaises(ValueError):
            study.load(self.root)
        stored.chmod(0o600)
        stored.write_text(json.dumps({**data, "original_english": False}))
        with self.assertRaises(ValueError):
            study.load(self.root)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            study.load(self.root)

    def test_no_private_content_in_cli_output(self):
        output = io.StringIO()
        data = self.fixture()
        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
            patch.object(study.private_io, "disable_crash_dumps"),
        ):
            with patch("sys.argv", ["study", "ingest", str(self.root), str(self.save(data))]):
                study.main()
                with self.assertRaises(SystemExit):
                    study.main()
                self.save({**data, "local_evaluation_only": False})
                with self.assertRaises(SystemExit):
                    study.main()
            with patch("sys.argv", ["study", "status", str(self.root)]):
                study.main()
        self.assertIn("Requests: 6", output.getvalue())
        for secret in ("UNIT_TEST", data["packet"], str(self.path), self.path.name):
            self.assertNotIn(secret, output.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_no_result_for_absent_or_small_samples(self):
        from scripts.score_design_writers import score

        self.assertEqual(score([], None, None)["status"], "unmeasured")
        report = score([("local", "text", None, "missing", "ring")], None, None)
        self.assertEqual(set(report), {"status", "writers", "requests"})
        self.assertNotIn("local", str(report))

    def test_complete_denominators_and_private_writer_bootstrap(self):
        from formacad.models import design_text
        from scripts import score_design_writers as check

        rows = []
        decisions = []
        for i in range(4):
            for item in study.cards(str(i), i):
                too_long = i == 0 and item.group == "missing"
                rows.append(
                    (
                        f"test-identity-{i}",
                        "private " * 193 if too_long else "fixture",
                        item.target,
                        item.group,
                        item.family,
                    )
                )
                draft = design_text.Proposal(item.target if i else None, "fixture")
                decisions.append(
                    {}
                    if too_long
                    else {m: [draft] * (3 if m in check.TRIPLES else 1) for m in check.METHODS}
                )
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(check, "_run", return_value=decisions),
        ):
            root = Path(work)
            (root / "release.json").write_text(json.dumps(dict(vocab=["test"])))
            results = check.score(rows, root, root)
        self.assertNotIn("test-identity", str(results))
        self.assertNotIn("fixture", str(results))
        self.assertEqual(results["complete"]["network"]["exact"], 36)
        self.assertEqual(results["complete"]["consensus"]["n"], 16)
        self.assertEqual(results["negative"]["consensus"]["exact"], 7)
        self.assertEqual(results["negative"]["network"]["input_errors"], 3)
        self.assertEqual(results["negative"]["lexicons"][1]["rejected"], 1)
        self.assertEqual(results["complete"]["lexicons"][1]["oov"], 1.0)
        self.assertEqual(results["complete"]["network"]["writer_interval"], [0.25, 1.0])
