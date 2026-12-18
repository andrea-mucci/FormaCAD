"""Offline, paired exact-graph and feature-reference evaluation. JSONL in, counts out."""

import json
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval.fcl_dimensions import _predictions
from formacad.eval.fcl_followup import _observe
from formacad.eval.fcl_pairs import reference
from formacad.eval.fcl_parametric import compare
from formacad.fcl import followup, reference_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.obligations import OWNERS
from formacad.fcl.parametric import Equation
from formacad.fcl.spec import FIELDS, TERM, Design, require

READERS = {"0.25": followup.Session, "0.26": reference_review.Session}


def _pair(row):
    require(row.keys() == {"text", "line", "refs", "target", "alternative"})
    original, _ = reference({k: row[k] for k in ("text", "line", "refs")})
    k, alt = row["target"], row["alternative"]
    require(k in FIELDS[original.family] and set(row["refs"]) == set(FIELDS[original.family]))
    other = Design(original.family, tuple((a, alt if a == k else b) for a, b in original.items))
    for design in (original, other):
        inspect_design(design)
    x, y = [Equation.parse(k, dict(d.items)[k]) for d in (original, other)]
    require(x.source != y.source and (x.operation, x.mm) == (y.operation, y.mm))
    return original, other


def _check_prompt(result, row, pair):
    k, refs = row["target"], row["refs"]
    q = result["question"]
    family, fields = _predictions(result)
    require(family == pair[0].family and q["kind"] == "reference")
    require(q["field"] == k and q["sentence"] == refs[k] and q["unit"] == "mm")
    require(q["owner"] == OWNERS[family][k])
    branch = pair[0].impact([k])
    require(not branch & fields.keys() and sorted(q["affected"]) == sorted(branch - {k}))
    require(len(q["options"]) == 2)
    for d in pair:
        binding = dict(d.items)[k]
        edge = Equation.parse(k, binding)
        options = [r for r in q["options"] if r["source"] == edge.source]
        require(len(options) == 1)
        option = options[0]
        require(option["binding"] == binding and option["equation"] == edge.record())
        require(
            option["sentence"] == refs[edge.source]
            and option["owner"] == OWNERS[family][edge.source]
        )


def _endpoint(session, result, row, design):
    k = row["target"]
    ref = Equation.parse(k, dict(design.items)[k])
    reply = dict(
        token=result["question"]["token"], field=k, source=ref.source, revision=result["revision"]
    )
    after = session.reply(reply)
    f, fields = _predictions(after)
    before = _predictions(result)[1]
    require(f == design.family and not after["question"] and not after["unresolved_sentences"])
    require(before == {a: b for a, b in fields.items() if a not in design.impact([k])})
    require(fields == {a: (v, row["refs"][a]) for a, v in design.items})
    require(
        after["revision"] != result["revision"] and after["confirmation"]["source"] == ref.source
    )
    values = design.resolve()
    for r in after["fields"]:
        a = r["field"]
        if TERM.fullmatch(fields[a][0]):
            require(Fraction(r["resolved_mm"]) == values[a])


def _ambiguous(reader, session, result, row, pair):
    k = row["target"]
    affected = pair[0].impact([k]) - {k}
    fields = _predictions(result)[1] if result else {}
    counts = Counter(
        cases=1,
        failed=int(result is None),
        suggested=int(k in fields),
        affected=len(affected),
        dependent_suggestions=len(affected & fields.keys()),
    )
    if not result or not result["question"]:
        return counts
    try:
        _check_prompt(result, row, pair)
    except FAIL:
        counts["wrong_question"] = 1
        return counts
    counts["targeted"] = 1
    for i, design in enumerate(pair):
        try:
            if i:
                session = reader()
                result = session.start(row["text"])
                _check_prompt(result, row, pair)
            _endpoint(session, result, row, design)
            counts["exact_replies"] += 1
        except FAIL:
            counts["failed_replies"] += 1
    counts["both_exact"] = int(counts["exact_replies"] == 2)
    return counts


def score(lines):
    totals = {m: {k: Counter() for k in ("complete", "ambiguous", "controls")} for m in READERS}
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        row = json.loads(raw, object_pairs_hook=unique)
        require(type(row) is dict)
        text = row["text"]
        segment(text)
        require(text not in seen)
        seen.add(text)
        pair = _pair(row) if "alternative" in row else None
        for method, reader in READERS.items():
            session = reader()
            result = _observe(session, text)
            if pair:
                totals[method]["ambiguous"].update(_ambiguous(reader, session, result, row, pair))
                continue
            fields = _predictions(result) if result else (None, {})
            stats = compare(row, *fields)
            stats["failed"] += int(result is None)
            stats["questions"] += int(bool(result and result["question"]))
            totals[method]["controls" if "controls" in stats else "complete"].update(stats)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
