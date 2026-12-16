"""Contract checks for the independent Gen-72 paired evaluation."""

from collections import Counter
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required
from formacad.eval.design_revisions import metadata, omitted_fields, records, spans
from formacad.kernel.design import edit, validate
from formacad.models.design_text import align_phrases, parse


_SIZES = {"shaft": 96, "planter": 48, "plate": 24, "ring": 24}
_KINDS = ("retained", "corrected", "ordinary")
_NEGATIVES = ("withdrawn", "ambiguous", "conflict", "unsupported")
_FIELDS = {"pair", "cluster", "family", "text", "issue", "target", "missing"}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text):
    return [float(token) for token in _NUMBER.findall(text)]


class TestDesignRevisions(unittest.TestCase):
    def test_revisions_panel_shape_and_coverage(self):
        rows = records()
        assert len(rows) == 384
        assert len({row["text"] for row in rows}) == 384
        assert all(set(row) == _FIELDS for row in rows)
        signatures = set()
        cells = Counter()
        by_program = Counter()
        order = Counter()
        omissions = {}
        for pair, (a, b) in enumerate(zip(rows[::2], rows[1::2])):
            assert a["pair"] == b["pair"] == a["cluster"] == b["cluster"] == pair
            program = a["target"]
            assert isinstance(program, Program) and b["target"] is None
            assert a["issue"] == "complete" and a["missing"] is None
            family = program.ops[0]
            assert a["family"] == b["family"] == family
            validate(program)
            signature = next(iter(program.values.values()))
            assert len(str(signature).split(".")[1]) == 4
            signatures.add(signature)
            meta = metadata(pair)
            assert set(meta) == {"kind", "negative", "field", "obsolete", "withdrawn"}
            kind, neg, field = meta["kind"], meta["negative"], meta["field"]
            assert kind == _KINDS[pair % 3] and neg == _NEGATIVES[pair % 4]
            assert field in program.values
            assert meta["withdrawn"] == (program.values[field] if neg == "withdrawn" else None)
            assert (meta["obsolete"] is not None) == (kind == "corrected")
            if kind == "corrected":
                nums = _numbers(a["text"])
                old_first = nums.index(meta["obsolete"]) < nums.index(program.values[field])
                order[family, neg, old_first] += 1
            if neg in ("withdrawn", "ambiguous"):
                assert b["issue"] == "omission" and b["missing"] == field
                omissions[pair] = field
            else:
                assert b["issue"] == neg and b["missing"] is None
            cells[family, kind, neg] += 1
            by_program[program.ops, kind] += 1

        assert len(signatures) == 192
        assert omissions == omitted_fields() and len(omissions) == 96
        for family, count in _SIZES.items():
            for neg in _NEGATIVES:
                assert order[family, neg, True] == order[family, neg, False] == count // 24
                for kind in _KINDS:
                    assert cells[family, kind, neg] == count // 12
        for ops in ASSEMBLY_PROGRAMS:
            count = _SIZES[ops[0]] // sum(o[0] == ops[0] for o in ASSEMBLY_PROGRAMS)
            for kind in _KINDS:
                assert by_program[ops, kind] == count // 3


    def test_revisions_streams_and_active_phrases(self):
        rows = records()
        for pair, (a, b) in enumerate(zip(rows[::2], rows[1::2])):
            target = a["target"]
            meta = metadata(pair)
            field = meta["field"]
            active = set(target.values.values())
            complete, other = _numbers(a["text"]), _numbers(b["text"])
            for row, numbers in ((a, complete), (b, other)):
                request = parse(row["text"], bindings=True, limit=192)
                assert len(request.tokens) < 192
                assert list(map(float, request.numbers)) == numbers
                assert len(numbers) == len(set(numbers)) <= 12
            if meta["obsolete"] is not None:
                assert meta["obsolete"] not in active
                assert set(complete) == active | {meta["obsolete"]}
            else:
                assert set(complete) == active
            if meta["negative"] == "conflict" and meta["obsolete"] is None:
                # One extra explicit mandate is needed when no previous value exists.
                assert len(other) == len(complete) + 1
                assert [v for v in other if v in active] == complete
            else:
                assert complete == other
            for alternative in set(other) - active:
                edit(target, **{field: alternative})

            phrases = spans(pair)
            request = parse(a["text"], bindings=True, limit=192)
            aligned = align_phrases(a["text"], request, phrases)
            assert set(aligned) == set(phrases) == set(required(target.ops))
            for key, phrase in phrases.items():
                assert phrase[0].isalnum() and phrase[-1].isalnum()
                assert a["text"].count(phrase) == 1
                assert _numbers(phrase) == [target.values[key]]
                if key not in {"ribs", "drains", "twist"}:
                    assert " mm" in phrase
                if key == "clearance":
                    assert ("radial" if a["family"] == "planter" else "diametral") in phrase
                left, right = aligned[key]
                hits = [n for n, pos in zip(request.numbers, request.positions) if left <= pos <= right]
                assert list(map(float, hits)) == [target.values[key]]
                if key != field:
                    assert b["text"].count(phrase) == 1


    def test_revisions_both_ambiguous_interpretations_are_feasible(self):
        for a in records()[::2]:
            meta = metadata(a["pair"])
            if meta["negative"] != "ambiguous":
                continue
            target = a["target"]
            family, field = a["family"], meta["field"]
            v = target.values
            if field == "clearance":
                alternate = v[field] / 2 if family == "planter" else v[field] * 2
            elif field == "height":
                alternate = v[field] - v["flange"] if family == "shaft" else v[field] + v["floor"]
            elif field == "diameter" and family == "planter":
                alternate = v[field] + 2 * v["wall"]
            elif field in {"diameter", "width"}:
                alternate = v[field] * 2
            elif field == "inset":
                alternate = v[field] + v["bore"] / 2
            else:
                assert field == "tolerance"
                alternate = v[field] / 2
            assert edit(target, **{field: alternate}) != target
