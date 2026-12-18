"""Aggregate offline dimension benchmark. Read JSONL on stdin.

Complete cases are {text, line, refs}. Optionally include a literal length
target and either missing (drop its sentence) or conflict (append a claim).
Adversarial controls are {text, family, target}. No text or keys in output.
"""

import json
import sys
from collections import Counter

from formacad.eval.fcl_pairs import reference
from formacad.eval.fcl_parametric import READERS, compare, extract
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.dimension_review import Session
from formacad.fcl.ground import segment
from formacad.fcl.obligations import OWNERS
from formacad.fcl.spec import FIELDS, TERM, UNITS, Design, require


def _predictions(result):
    require(result["approved"] is False and "line" not in result)
    return result["family"], {
        r["field"]: (r["suggestion"], r["sentence"]) for r in result["fields"] if "suggestion" in r
    }


def _variant(row, kind, d):
    k = row["target"]
    require(k in FIELDS[d.family] and UNITS[k] == "mm" and not TERM.fullmatch(dict(d.items)[k]))
    dropped = row["refs"][k]
    original = [p.quote for p in segment(row["text"])]
    changed = [p.quote for p in segment(row[kind])]
    if kind == "missing":
        require(list(row["refs"].values()).count(dropped) == 1)
        require(changed == original[: dropped - 1] + original[dropped:])
    else:
        require(changed[:-1] == original)
    truth = {}
    for name, value in d.items:
        index = row["refs"][name]
        if kind == "missing" and index > dropped:
            index -= 1
        truth[name] = (value, len(changed) + 1 if name == k else index)
    return truth


def _observe(method, text):
    if method in READERS:
        return (*extract(READERS[method], text), None, None)
    session = Session()
    try:
        result = session.start(text)
    except FAIL:
        return None, {}, None, None
    return (*_predictions(result), result, session)


def _exchange(row, kind, design, method, truth):
    k = row["target"]
    family, fields, result, session = _observe(method, row[kind])
    affected = design.impact([k]) - {k}
    others = truth.keys() - affected - {k}
    right = {a for a in others if family == design.family and fields.get(a) == truth[a]}
    stats = Counter(
        cases=1,
        failed=int(family is None),
        suggested=int(k in fields),
        dependent_fields=len(affected),
        dependent_suggestions=len(affected & fields.keys()),
        unrelated_fields=len(others),
        unrelated_correct=len(right),
        unrelated_wrong=len((others & fields.keys()) - right),
        all_unrelated=int(right == others),
    )
    q = result and result["question"]
    if not q:
        return stats
    ok = (
        family == design.family
        and q["field"] == k
        and q["unit"] == "mm"
        and q["kind"] == kind
        and q["owner"] == OWNERS[family][k]
        and set(q["affected"]) == affected
        and k not in fields
    )
    if kind == "conflict":
        ok = (
            ok
            and not affected.intersection(fields)
            and len(q["choices"]) == 2
            and any(
                (c["value"], c["sentence"]) == (truth[k][0], row["refs"][k]) for c in q["claims"]
            )
            and any(
                c["sentence"] == truth[k][1] - 1 and c["value"] != truth[k][0] for c in q["claims"]
            )
        )
    if not ok:
        stats["wrong_question"] = 1
        return stats
    stats["targeted"] = 1
    try:
        after = session.reply(
            dict(
                token=q["token"], revision=result["revision"], field=k, value=truth[k][0], unit="mm"
            )
        )
    except FAIL:
        stats["answer_held"] = 1
        return stats
    exact = _predictions(after) == (family, truth) and after["question"] is None
    stats["exact_after" if exact else "wrong_after"] = 1
    return stats


def score(lines):
    methods = (*READERS, "dimensions")
    counts = {
        m: {group: Counter() for group in ("complete", "conflict", "missing", "controls")}
        for m in methods
    }
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        row = json.loads(raw, object_pairs_hook=unique)
        require(type(row) is dict)
        control = row.keys() == {"text", "family", "target"}
        kind = None
        if control:
            base = row
        else:
            base = {k: row[k] for k in ("text", "line", "refs")}
            require(
                type(base["refs"]) is dict
                and base["refs"].keys() == set(FIELDS[Design.parse(base["line"]).family])
            )
            design, _ = reference(base)
            if row != base:
                kind = "missing" if "missing" in row else "conflict"
                require(row.keys() == base.keys() | {kind, "target"})
                truth = _variant(row, kind, design)
        for key in ("text", kind) if kind else ("text",):
            segment(row[key])
            require(row[key] not in seen)
            seen.add(row[key])
        for method in methods:
            family, fields, out, _ = _observe(method, row["text"])
            target = counts[method]["controls" if control else "complete"]
            target.update(compare(base, family, fields))
            target["failed"] += int(family is None)
            target["questions"] += int(bool(out and out["question"]))
            if kind:
                counts[method][kind].update(_exchange(row, kind, design, method, truth))
    require(seen)
    return counts


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
