"""Historical source integrity, measurement interpretation and review-only behavior."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cadbench import human13 as model, human13_data as data


def fixture():
    rev = dict(
        post_id=1,
        post_type="question",
        revision_number=1,
        revision_guid="original",
        creation_date=1577836800,
        content_license="CC BY-SA 4.0",
        user=dict(account_id=7),
        body="<p>Width 5 mm</p>",
    )
    pin = dict(
        site="engineering",
        id=1,
        url="fixture",
        revision="original",
        date="2020-01-01",
        body_sha256=data.digest(rev["body"]),
        author_sha256=data.author_key(rev),
        labels=[[0, 6, "w"]],
    )
    return pin, rev


class Historical(unittest.TestCase):
    def test_prose_only(self):
        body = "<blockquote><p>3 mm</p></blockquote><p>Width &amp; height <a href='#'>1 cm</a><code>2 cm</code> 4 mm.</p><pre>8 mm</pre>"
        self.assertEqual(data.paragraphs(body), ["Width & height 4 mm."])
        self.assertEqual([m["mm"] for m in data.extract(body)], [4.0])

    def test_source_pins(self):
        pin, rev = fixture()
        self.assertEqual(list(data.validate(pin, rev))[0]["role"], "width")
        for key, value in dict(
            post_id=2,
            post_type="answer",
            revision_number=2,
            revision_guid="later",
            body="changed",
            creation_date=1700000000,
            content_license="other",
            user=dict(account_id=8),
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(data.validate(pin, rev | {key: value}))
        with self.assertRaises(ValueError):
            list(data.validate(pin | dict(labels=[[1, 5, "d"]]), rev))

    def test_offline_and_leakage(self):
        pin, rev = fixture()
        with TemporaryDirectory() as tmp, patch.object(data, "urlopen", side_effect=AssertionError):
            cache = Path(tmp)
            pins = cache / "manifest.json"
            with self.assertRaisesRegex(ValueError, "Missing cached"):
                list(data.sources([pin], cache, True))
            (cache / "engineering-1.json").write_text(json.dumps(rev))
            with patch.object(data, "PINS", pins):
                for site, error in [
                    ("engineering", "Repeated normalized"),
                    ("blender", "Writer crosses"),
                ]:
                    other = rev | dict(post_id=2)
                    if site == "blender":
                        other["body"] = "<p>Longer 9 mm</p>"
                    (cache / f"{site}-2.json").write_text(json.dumps(other))
                    p2 = pin | dict(
                        id=2,
                        site=site,
                        body_sha256=data.digest(other["body"]),
                        labels=[[0, 7, "l"]] if site == "blender" else pin["labels"],
                    )
                    pins.write_text(json.dumps(dict(questions=[pin, p2])))
                    with self.assertRaisesRegex(ValueError, error):
                        list(data.rows(cache, True))

    def test_report_and_attribution(self):
        report = json.loads(model.OUT.read_text())
        self.assertEqual(report["sources_sha256"], model.signature()["sources_sha256"])
        pins = json.loads(data.PINS.read_text())["questions"]
        writers = {}
        labels = {}
        sizes = Counter()
        for pin in pins:
            self.assertTrue(pin["profile"].startswith("https://"))
            self.assertTrue(pin["title"] and pin["author"])
            writer = pin["author_sha256"]
            split = data.split(pin["site"], writer)
            self.assertEqual(writers.setdefault(writer, split), split)
            for paragraph, start, role in pin["labels"]:
                labels[pin["site"], pin["id"], paragraph, start] = (split, data.ROLES[role])
                sizes[split] += 1
        self.assertEqual(sizes, {k: v["mentions"] for k, v in report["splits"].items()})
        self.assertEqual(len(labels), sum(sizes.values()))
        for split in ("validation", "test", "transfer"):
            result = report[split]
            records = result["records"]
            self.assertEqual(len(records), sizes[split])
            self.assertEqual(
                result["model"]["correct"], sum(r["prediction"] == r["role"] for r in records)
            )
            self.assertEqual(result["targeted"]["n"], sum(r["targeted"] for r in records))
            for r in records:
                self.assertEqual(
                    labels.pop((r["site"], r["post"], r["paragraph"], r["start"])),
                    (split, r["role"]),
                )


class Interpretation(unittest.TestCase):
    def test_units_spans_and_limits(self):
        text = "Use 1.25 inches, .4 mm and −2 centimetres."
        rows = list(data.mentions(text))
        self.assertEqual([m["mm"] for m in rows], [31.75, 0.4, -20.0])
        for m in rows:
            self.assertEqual(text[m["start"] : m["end"]], m["text"])
        self.assertEqual(
            model.suggest("5,2 mm or 1/2 inch, 40 mm/s and 3 mm², 2 to 5 mm, width 8"), []
        )
        with self.assertRaises(ValueError):
            model.suggest("x" * 12001)

    def test_mask_and_question_policy(self):
        a, b = [
            next(data.mentions(s)) for s in ("width 7 mm at 50 degrees", "width 8 cm at 12 degrees")
        ]
        self.assertTrue(model.vector(a, True).equal(model.vector(b, True)))
        for role, score in (("width", 0.4), ("unspecified", 1.0)):
            q = model.question(a, role, score, 0.85)
            self.assertFalse(q["targeted"])
            self.assertNotIn(role, q["question"])
        self.assertGreater(model.tune_threshold(["height"], ["width"], [1.0]), 1)

    def test_shipped_weights(self):
        hints = model.suggest("The wall is 3 mm thick. I want a bore 2 cm in diameter.")
        self.assertEqual(
            [(m["mm"], m["role"]) for m in hints], [(3, "thickness"), (20, "diameter")]
        )
        for hint in hints:
            self.assertTrue(hint["targeted"])
            self.assertIn(hint["role"], hint["question"])
            self.assertTrue(hint["question"].endswith("?"))
            self.assertNotIn("request", hint)
