"""Synthetic fixtures only. No volunteer submissions or private checkpoints are distributed."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import human8_intake as h, wording7
from tests.test_unified_review import STUB


def fixture():
    text = (
        "🔧 Could I have a 13.1 by 7.6 by 1 cm plate. "
        "I would like a 9 mm hole at X −24 mm Y 3 mm, "
        "then a 17 mm by 12 mm window at X 32 mm. Keep Y linked to feature 1."
    )

    def span(s):
        i = text.index(s)
        return [i, i + len(s)]

    def quantity(s, u="mm"):
        pos = text.index(s + " " + u) if s + " " + u in text else text.index(s)
        j = text.index(u, pos)
        return dict(value=[pos, pos + len(s)], unit=[j, j + len(u)])

    req = wording7.reference([("hole", -24, 3, 9), ("rectangle", 32, "f1_y", 17, 12)])
    req["parameters"].update(width=131, depth=76, thickness=10)
    spans = dict(
        plate=span("plate"),
        f1=span("hole"),
        f2=span("window"),
        width=quantity("13.1", "cm"),
        depth=quantity("7.6", "cm"),
        thickness=quantity("1", "cm"),
        f1_diameter=quantity("9"),
        f1_x=quantity("−24"),
        f1_y=quantity("3"),
        f2_length=quantity("17"),
        f2_width=quantity("12"),
        f2_x=quantity("32"),
        f2_y=dict(link=span("linked to feature 1")),
    )
    source = dict(
        schema=h.old.SCHEMA,
        split="train",
        author="writer_a",
        layout="family_a",
        text=text,
        request=req,
        **dict.fromkeys(h.old.FLAGS, True),
    )
    return dict(schema=h.SCHEMA, submission=source, spans=spans, reviewed=True)


def held():
    return fixture()["submission"] | dict(
        split="test",
        author="writer_b",
        layout="family_b",
        text="secretword " * 170,
        request=wording7.reference([("boss", -33, 4, 10, 5), ("hole", 31, 3, 9)]),
    )


class Private(unittest.TestCase):
    def test_free_wording_and_mixed_units(self):
        raw = fixture()
        source, row = h.validate(raw, "train")
        with self.assertRaises(ValueError):
            h.old.validate(source, "train")
        self.assertEqual(set(row), {"text", "request", "spans"})
        _, labels = h.model8.encode_row(row)
        self.assertEqual(sum(y == 1 for _, y in labels), 1)
        test = h.validate(held(), "test")[1]
        self.assertEqual(h.score([test], None)["refused"], 1)

    def test_review_and_consistency(self):
        raw = fixture()
        for key, value in [("reviewed", 1), ("schema", "old")]:
            with self.assertRaises(ValueError):
                h.validate(raw | {key: value}, "train")
        for change in [
            dict(text=raw["submission"]["text"] + " Round all corners."),
            dict(consent_local_use=False),
            dict(split="test"),
            dict(rights_confirmed=1),
            dict(human_authored=False),
            dict(text=raw["submission"]["text"].replace("feature 1", "feature 2")),
            dict(text=raw["submission"]["text"].replace("−24", "−23")),
            dict(text=raw["submission"]["text"] + " and 7 mm"),
        ]:
            with self.assertRaises(ValueError):
                h.validate(raw | dict(submission=raw["submission"] | change), "train")
        for key, value in [
            ("plate", [False, 1]),
            ("f1", [0, 999]),
            ("f2", raw["spans"]["f1"]),
            ("f1_y", raw["spans"]["f1_x"]),
            ("f2_y", dict(link=[2, 2])),
            ("width", raw["spans"]["width"] | dict(unit=raw["spans"]["f1_y"]["unit"])),
        ]:
            with self.assertRaises(ValueError):
                h.validate(raw | dict(spans=raw["spans"] | {key: value}), "train")

    def test_identical_inputs_despite_rewording(self):
        train = [dict(text="Plate 120 by 67 by 8 mm")]
        with self.assertRaisesRegex(ValueError, "tokenization"):
            h.check_inputs([], train, [dict(text="SLAB 92 by 58 by 6 mm")])

    @patch.object(h.model8_train, "public_rows", return_value=[])
    def test_split_and_public_overlap(self, _rows):
        raw = fixture()
        with tempfile.TemporaryDirectory() as d:
            a, b = [Path(d) / s for s in ("train", "test")]
            a.write_text(json.dumps(raw))
            with patch.object(h, "public_rows", return_value=[]):
                b.write_text(json.dumps(held()))
                train, test = h.collect([a], [b])
                self.assertEqual([len(train), len(test)], [1, 1])
                for change in [
                    dict(author="WRITER_A"),
                    dict(layout="family_a"),
                    dict(request=raw["submission"]["request"]),
                    dict(text=raw["submission"]["text"].upper()),
                ]:
                    b.write_text(json.dumps(held() | change))
                    with self.assertRaises(ValueError):
                        h.collect([a], [b])
            b.write_text(json.dumps(held()))
            with patch.object(h, "public_rows", return_value=[train[0]]):
                with self.assertRaisesRegex(ValueError, "public wording"):
                    h.collect([a], [b])
            with patch.object(h, "public_rows", return_value=[train[0] | dict(text="other")]):
                with self.assertRaisesRegex(ValueError, "Public graph"):
                    h.collect([a], [b])

    def test_local_fit_isolation(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        train = [h.validate(fixture(), "train")[1]]
        test = [h.validate(held(), "test")[1]]
        fit = h.model8_train.train

        def tiny(path, extra):
            self.assertEqual(extra, train)
            fit(path, extra=extra, epochs=1)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(h.model8_train, "public_rows", return_value=[]),
            patch.object(h.model8_train, "train", tiny),
        ):
            out = Path(d) / "private"
            result = h.fit(train, test, out)
            self.assertEqual(result["after"]["refused"], 1)
            self.assertNotIn(
                "secretword", torch.load(out / "model8.pt", weights_only=True)["vocab"]
            )
            self.assertNotIn(train[0]["text"], (out / "aggregate.json").read_text())
            with self.assertRaises(FileExistsError):
                h.fit(train, test, out)

    @unittest.skipUnless(shutil.which("node"), "Node required for offline review")
    def test_offline_review_roundtrip(self):
        html = (Path(__file__).resolve().parents[1] / "scripts/annotate8.html").read_text()
        js = html.split("<script>")[1].split("</script>")[0]
        check = """
        assert.throws(()=>load({...expected.submission,split:'test'}));
        load(expected.submission);
        assert.equal($('save').disabled,true);
        fields.forEach(({key,kind},i)=>{
          const [a,b]=kind?expected.spans[key][kind]:expected.spans[key];
          const utf16=n=>Array.from(submission.text).slice(0,n).join('').length;
          $('text').selectionStart=utf16(a);$('text').selectionEnd=utf16(b);
          $('field').value=String(i);$('mark').onclick();
        });
        $('review').checked=true;$('review').onchange();
        assert.equal($('save').disabled,false);$('save').onclick();
        file.text().then(raw=>assert.deepEqual(JSON.parse(raw),expected));
        """
        result = subprocess.run(
            ["node", "-"],
            input=STUB.replace("reviewed.json", "reviewed-training.jsonl")
            + js
            + "\nconst expected="
            + json.dumps(fixture())
            + ";\n"
            + check,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
