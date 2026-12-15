"""Integrity checks for the independent, evaluation-only English holdout."""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
import re
import unittest

from formacad.data.design_schema import PROGRAMS, required
from formacad.eval.design_blind import _EXTRAS, _TERMS, samples


_DIGEST = "017880824b2bcd05fa08e4864dbac2935403e42bdd6674d2178b7152a0a59970"
_NUMBER = r"(?<![\d.])([+-]\d+deg|\d+(?:\.\d+)?(?:mm|cm)|\d+)(?!\w)"


def _ops(text):
    if "rectangular plate" in text:
        ops = ["plate"]
        if "4 corner through holes" in text:
            ops.append("drill")
        if "centered circular pocket" in text:
            ops.append("pocket")
    elif "coaxial seat" in text:
        ops = ["ring", "seat"]
    else:
        assert "cylindrical planter" in text
        ops = ["planter"]
        if "raised spiral ribs" in text:
            ops.append("spiral")
        if "floor drains" in text:
            ops.append("drain")
        if "matching saucer" in text:
            ops.append("saucer")
    return tuple(ops)


def _values(text, family):
    # Recover the labelled values from rendered English, without consulting
    # row numbers, the dimension sampler, or the formatter.
    found = defaultdict(list)
    for field, (heading, phrase, sentence) in _TERMS[family].items():
        patterns = [re.escape(heading) + r"(?: = | )" + _NUMBER]
        for template in (phrase, sentence):
            patterns.append(_NUMBER.join(map(re.escape, template.split("{}"))))
        for pattern in patterns:
            for value in re.findall(pattern, text):
                if field in ("ribs", "drains"):
                    assert value.isdigit()
                    amount = int(value)
                elif field == "twist":
                    assert re.fullmatch(r"[+-]\d+deg", value)
                    amount = int(value[:-3])
                else:
                    assert value.endswith(("mm", "cm"))
                    amount = float(Decimal(value[:-2]) * (10 if value.endswith("cm") else 1))
                found[field].append(amount)
    return found


class BlindDesignTest(unittest.TestCase):
    def test_digest_and_size(self):
        rows = list(samples())
        self.assertEqual(len(rows), 180)
        self.assertEqual(len({t for t, _ in rows}), 180)
        payload = [[t, p.to_dict() if p else None] for t, p in rows]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(sha256(encoded).hexdigest(), _DIGEST)
        for i, (text, _) in enumerate(rows):
            tokens = re.findall(r"[A-Za-z]+|\d+|[^A-Za-z0-9\s]", text)
            self.assertLessEqual(len(tokens), 105, i)

    def test_variants_and_geometry(self):
        rows = list(samples())[:120]
        counts = Counter(p.ops for _, p in rows)
        self.assertEqual(set(counts), set(PROGRAMS))
        self.assertEqual(len({json.dumps(p.to_dict()) for _, p in rows}), 120)
        signs = set()
        for i, (text, p) in enumerate(rows):
            family = ("plate", "ring", "planter")[i // 40]
            self.assertEqual(p.ops[0], family)
            self.assertEqual(counts[p.ops], (10, 40, 5)[i // 40])
            marker = ("length", "height", "floor")[i // 40]
            v = p.values
            self.assertAlmostEqual(v[marker] % 1, 0.05)
            self.assertIn(f"{v[marker]}mm", text)
            if family == "plate":
                self.assertGreaterEqual(v["length"], 90)
                self.assertGreaterEqual(v["width"], 60)
                self.assertGreater(v["length"], v["width"])
                self.assertGreater(v["thickness"], v.get("depth", 0))
            elif family == "ring":
                self.assertGreater(v["clearance"], 2 * v["tolerance"])
                self.assertGreater(v["diameter"], v["bore"])
            elif "twist" in v:
                signs.add(v["twist"] > 0)
                self.assertIn(f"{v['twist']:+g}deg", text)
        self.assertEqual(signs, {True, False})

    def test_rendered_fields_and_reasons_to_ask(self):
        for i, (text, target) in enumerate(samples()):
            with self.subTest(row=i):
                ops = _ops(text)
                fields = set(required(ops))
                found = _values(text, ops[0])
                self.assertTrue(set(found) <= fields)
                extras = sum(extra in text for extra in _EXTRAS[ops[0]])
                missing = len(fields - set(found))
                repeated = sum(len(v) - 1 for v in found.values())
                self.assertEqual(missing, int(120 <= i < 140))
                self.assertEqual(repeated, int(140 <= i < 160))
                self.assertEqual(extras, int(i >= 160))
                self.assertTrue(all(len(set(v)) == len(v) for v in found.values()))
                if i < 120:
                    self.assertEqual(ops, target.ops)
                    self.assertEqual({k: v[0] for k, v in found.items()}, target.values)
                else:
                    self.assertIsNone(target)
