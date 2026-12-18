"""Aggregate benchmark of source-bound dimensions and two explicit replies.

JSONL accepts text/line/refs or text/family/target controls. A dialogue row
adds target, alternative (mm decimal), extra (competing sentence) and other
(an independent leaf input to omit). Derive three *paired* variants per row.
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass

from formacad.eval.fcl_dimensions import _predictions
from formacad.eval.fcl_pairs import reference
from formacad.eval.fcl_parametric import compare
from formacad.fcl import dimension_review, followup
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.obligations import OWNERS
from formacad.fcl.spec import FIELDS, TERM, UNITS, Design, literal, require

READERS = {"0.24": dimension_review.Session, "0.25": followup.Session}


@dataclass(frozen=True)
class Variant:
    kind: str
    text: str
    design: Design
    truth: dict
    target: str
    other: str
    claims: tuple


def variants(row, d):
    k, other, alt = row["target"], row["other"], row["alternative"]
    original = dict(d.items)
    require(
        k != other
        and all(
            a in original and UNITS[a] == "mm" and not TERM.fullmatch(original[a])
            for a in (k, other)
        )
    )
    require(d.impact([other]) == {other} and len(d.impact([k])) > 1)
    require(type(alt) is str and literal(alt) == alt and original[k] != alt)
    inspect_design(Design(d.family, tuple((a, alt if a == k else b) for a, b in d.items)))
    spans = segment(row["text"])
    refs = row["refs"]
    require(all(list(refs.values()).count(refs[a]) == 1 for a in (k, other)))
    require(len(segment(row["extra"])) == 1)
    for kind in ("conflict", "missing", "dual"):
        drop = refs[other] if kind != "conflict" else None
        text = row["text"]
        if drop:
            text = ". ".join(p.quote for p in spans if p.index != drop) + "."
        if kind != "missing":
            text = text.rstrip().removesuffix(".") + ". " + row["extra"]
        parts = segment(text)
        require(len(parts) == len(spans) - int(bool(drop)) + int(kind != "missing"))

        def index(a):
            return refs[a] - int(bool(drop and refs[a] > drop))

        truth = {a: (b, index(a)) for a, b in d.items}
        claims = ()
        if kind != "missing":
            claims = (truth[k], (alt, len(parts)))
            truth[k] = (original[k], len(parts) + 1)
        if drop:
            truth[other] = (original[other], len(parts) + (2 if claims else 1))
        yield Variant(
            kind,
            text,
            d,
            truth,
            other if not claims else k,
            other if kind == "dual" else "",
            claims,
        )


def _observe(session, text):
    try:
        return session.start(text)
    except FAIL:
        return None


def _matches(result, case, key, claims):
    q = result["question"]
    family, fields = _predictions(result)
    affected = case.design.impact([key]) - {key}
    return (
        family == case.design.family
        and key not in fields
        and q["field"] == key
        and q["owner"] == OWNERS[family][key]
        and q["unit"] == "mm"
        and q["kind"] == ("conflict" if claims else "missing")
        and sorted(q["affected"]) == sorted(affected)
        and sorted(q["choices"]) == sorted(v for v, _ in claims)
        and sorted((c["value"], c["sentence"]) for c in q["claims"]) == sorted(claims)
        and (not claims or not fields.keys() & affected)
        and (not claims or case.other not in fields)
    )


def _exchange(session, result, case):
    k = case.target
    affected = case.design.impact([k]) - {k}
    others = case.truth.keys() - affected - {k, case.other}
    family, fields = _predictions(result) if result else (None, {})
    right = {a for a in others if family == case.design.family and fields.get(a) == case.truth[a]}
    counts = Counter(
        cases=1,
        failed=int(result is None),
        suggested=int(k in fields),
        other_suggested=int(case.other in fields),
        dependent_fields=len(affected),
        dependent_suggestions=len(affected & fields.keys()),
        unrelated_fields=len(others),
        unrelated_correct=len(right),
        unrelated_wrong=len((fields.keys() & others) - right),
        all_unrelated=int(others == right),
    )
    for step, key in enumerate((k, case.other) if case.other else (k,)):
        if not result or not result["question"]:
            return counts
        prefix = "second_" if step else ""
        if not _matches(result, case, key, () if step else case.claims):
            counts[prefix + "wrong_question"] = 1
            return counts
        counts[prefix + "targeted"] = 1
        value, citation = case.truth[key]
        try:
            after = session.reply(
                dict(
                    token=result["question"]["token"],
                    field=key,
                    revision=result["revision"],
                    value=value,
                    unit="mm",
                )
            )
        except FAIL:
            counts[prefix + "held"] = 1
            return counts
        family, new = _predictions(after)
        stable = case.truth.keys() - case.design.impact([key])
        if any(fields.get(a) != new.get(a) for a in stable):
            counts["changed_unrelated"] = 1
            return counts
        if (
            family != case.design.family
            or new.get(key) != (value, citation)
            or any(case.truth.get(a) != binding for a, binding in new.items())
        ):
            counts["wrong_after"] = 1
            return counts
        result, fields = after, new
        if not step and case.other:
            if case.other in fields:
                counts["other_guessed"] = 1
                return counts
            counts["driver_restored"] = 1
            if affected <= fields.keys():
                counts["branch_restored"] = 1
            if fields.keys() == case.truth.keys() - {case.other}:
                counts["only_omission_left"] = 1
    counts[
        "exact_after" if fields == case.truth and not result["question"] else "partial_after"
    ] = 1
    return counts


def score(lines):
    methods = {
        m: {k: Counter() for k in ("complete", "controls", "conflict", "missing", "dual")}
        for m in READERS
    }
    seen = set()

    def register(text):
        segment(text)
        require(text not in seen)
        seen.add(text)

    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        row = json.loads(raw, object_pairs_hook=unique)
        require(type(row) is dict)
        register(row["text"])
        control = row.keys() == {"text", "family", "target"}
        probes = []
        if control:
            base = row
        else:
            base = {k: row[k] for k in ("text", "line", "refs")}
            require(
                type(base["refs"]) is dict
                and base["refs"].keys() == set(FIELDS[Design.parse(base["line"]).family])
            )
            d, _ = reference(base)
            if row != base:
                require(row.keys() == base.keys() | {"target", "other", "alternative", "extra"})
                probes = list(variants(row, d))
                for case in probes:
                    register(case.text)
        for method, reader in READERS.items():
            result = _observe(reader(), row["text"])
            f, fields = _predictions(result) if result else (None, {})
            counts = methods[method]["controls" if control else "complete"]
            counts.update(compare(base, f, fields))
            counts["failed"] += int(result is None)
            counts["questions"] += int(bool(result and result["question"]))
            for case in probes:
                session = reader()
                methods[method][case.kind].update(
                    _exchange(session, _observe(session, case.text), case)
                )
    require(seen)
    return methods


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
