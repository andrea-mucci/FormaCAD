"""Integrity checks for the blind requests. No learned parser is involved."""

from collections import Counter
from decimal import Decimal
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, required
from formacad.eval.design_challenge import _EXTRA, _FIELDS, _REQUESTS, cases
from formacad.kernel import design


class TestDesignChallenge(unittest.TestCase):
    def test_challenge_balance_and_reproducibility(self):
        panel = cases()
        assert len(panel) == len({row.text for row in panel}) == 390
        assert panel == cases()
        faults = ("missing", "duplicate", "conflicting", "unsupported", "unit")
        for family in ("plate", "ring", "planter", "shaft"):
            ordinary = [row for row in panel if row.family == family and row.group != "axis"]
            assert Counter(row.group for row in ordinary) == {
                "positive": 60,
                **dict.fromkeys(faults, 6),
            }
            assert all((row.target is None) == (row.group in faults) for row in ordinary)
        positive = [row.target for row in panel if row.group == "positive"]
        assert {p.ops for p in positive} == set(ASSEMBLY_PROGRAMS)
        assert len({(p.ops, tuple(p.values.items())) for p in positive}) == len(positive)
        assert {p.values["twist"] > 0 for p in positive if "spiral" in p.ops} == {True, False}

    def test_challenge_split_and_geometry(self):
        anchor = {"plate": "length", "ring": "height", "planter": "floor"}
        for row in cases():
            program = row.target
            if not program:
                continue
            assert program.ops[0] == row.family
            if row.family == "shaft":
                assert 36.1 <= program.values["diameter"] <= 42
            else:
                tenths = Decimal(str(program.values[anchor[row.family]])) * 10
                assert tenths % 7 == 3
            assert design.validate(program) is not False

    def test_axis_pairs_swap_only_the_labels_and_targets(self):
        panel = cases()
        positions = [i for i, row in enumerate(panel) if row.group == "axis"]
        assert len(positions) == 30
        label = re.compile(r"\b(length|width|X|Y)\b")
        for i, j in zip(positions[::2], positions[1::2]):
            assert i + 1 == j
            a, b = panel[i], panel[j]
            assert a.family == b.family == "plate"
            terms = label.findall(a.text)
            assert set(terms) in ({"X", "Y"}, {"length", "width"})
            assert label.findall(b.text) == terms[::-1]
            assert label.sub("_", a.text) == label.sub("_", b.text)
            assert a.target.ops == b.target.ops
            values = a.target.values
            assert values["length"] != values["width"]
            assert b.target.values == dict(values, length=values["width"], width=values["length"])

    def test_rendered_quantities_and_faults(self):
        # Check the final text independently of the formatting and unit conversions.
        labels = {
            label: field
            for fields in _FIELDS.values()
            for field, spec in fields.items()
            for label in spec[2:]
        }
        for axis, field in (("X", "length"), ("Y", "width")):
            labels.update(
                {
                    field: field,
                    axis + " dimension": field,
                    "size along " + axis: field,
                    "extent in " + axis: field,
                }
            )
        label = "(" + "|".join(sorted(labels, key=len, reverse=True)) + ")"
        measure = r"([+-]?\d+(?:\.\d+)?) *(mm/cm|mm²|mm|cm|degrees|deg|kg|in\b)?"
        pattern = re.compile(
            label + r"(?: to | = | )" + measure + "|" + measure + " *for the " + label
        )
        angles = set()
        for row in cases():
            seen = {}
            units = set()
            invalid = 0
            for match in pattern.finditer(row.text):
                before, n1, u1, n2, u2, after = match.groups()
                field = labels[before or after]
                numeric, unit = n1 or n2, u1 or u2
                units.add(unit)
                if field == "twist":
                    assert numeric[0] in "+-" and unit in ("deg", "degrees")
                    angles.add(unit)
                elif field in ("ribs", "drains"):
                    assert numeric.isdigit() and unit is None
                else:
                    assert "." in numeric
                    invalid += unit not in ("mm", "cm")
                value = Decimal(numeric) * (10 if unit == "cm" else 1)
                seen.setdefault(field, []).append(float(value))
            assert sum(map(len, seen.values())) == len(re.findall(r"\d+(?:\.\d+)?", row.text))
            assert invalid == (row.group == "unit")
            repeated = [v for v in seen.values() if len(v) > 1]
            if row.group in ("duplicate", "conflicting"):
                assert len(repeated) == 1
                first, second = repeated[0]
                assert (first == second) == (row.group == "duplicate")
            else:
                assert not repeated
            # Infer the intended operations from requested features, including
            # features where the only measurement has been removed.
            intended = tuple(
                op
                for op in _FIELDS
                if (op == "seat" and row.family == "ring")
                or (op == "housing" and row.family == "shaft")
                or any(sentence in row.text for sentence in _REQUESTS.get(op, ()))
            )
            expected = set(required(intended))
            assert set(seen) <= expected
            assert len(expected - set(seen)) == (row.group == "missing")
            bad_features = sum(extra in row.text for extra in _EXTRA[row.family])
            assert bad_features == (row.group == "unsupported")
            if row.target:
                assert {"mm", "cm"} <= units
                assert row.target.ops == intended
                assert {k: v[0] for k, v in seen.items()} == row.target.values
        assert angles == {"deg", "degrees"}
