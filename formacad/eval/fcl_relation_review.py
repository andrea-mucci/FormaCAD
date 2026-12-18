"""Offline relationship dialogue scoring, with caller-confirmed pair scope.

One JSONL case per request. Supply text, canonical line, refs, names in the
line's role order, and optionally ambiguous=true for an unstated gap basis.
One zero citation marks an omitted literal. A control contains only text
and group. Only the text reaches the reader. Emit aggregate counts only.
"""

import json
import re
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval.fcl_conversation import _answer, _checked, _revision
from formacad.fcl import drive_review, relation_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.spec import FIELDS, Design, literal, require
from formacad.fcl.transmission import FAMILY, ROLES

READERS = {"0.33": drive_review, "0.34": relation_review}


def _branches(row):
    require(
        set(row)
        in ({"text", "line", "refs", "names"}, {"text", "line", "refs", "names", "ambiguous"})
    )
    spans = segment(row["text"])
    base = Design.parse(row["line"])
    require(base.family == FAMILY and base.line == row["line"])
    refs, names = row["refs"], row["names"]
    require(type(refs) is dict and refs.keys() == set(FIELDS[FAMILY]))
    require(all(type(i) is int and 0 <= i <= len(spans) for i in refs.values()))
    require(type(names) is list and len(names) == 2)
    require(all(type(n) is str and re.fullmatch(r"[A-Z][A-Za-z0-9_]{0,31}", n) for n in names))
    require(names[0].lower() != names[1].lower())
    terms = dict(base.items)
    require(terms["driver"] != terms["driven"])
    for k, name in zip(ROLES, names, strict=True):
        require(refs[k])
        quote = spans[refs[k] - 1].quote
        for word in (name, terms[k]):
            require(re.search(rf"\b{re.escape(word)}\b", quote))
    absent = [k for k, i in refs.items() if not i]
    require(len(absent) <= 1 and type(row.get("ambiguous", False)) is bool)
    if row.get("ambiguous"):
        require(not absent)
        follow = [("gap", "total"), ("gap", "per_side")]
    elif absent:
        key = absent[0]
        follow = [(key, literal(terms[key]))]
    else:
        follow = [(None, None)]
    for index, name in enumerate(names):
        sources, values = refs.copy(), terms.copy()
        if index:
            for mapping in (sources, values):
                mapping["driver"], mapping["driven"] = mapping["driven"], mapping["driver"]
        for field, answer in follow:
            if answer == "per_side":
                values["gap"] = decimal(Fraction(terms["gap"]) * 2)
            design = Design(FAMILY, tuple(values.items()))
            inspect_design(design)
            yield name, design, sources, field, answer


def _match(view, design, refs, hidden, stats):
    family, fields = _checked(view)
    expected = {k: (term, refs[k]) for k, term in design.items if k not in hidden}
    stats["wrong_fields"] += sum(expected.get(k) != claim for k, claim in fields.items())
    stats["premature"] += len(hidden.intersection(fields))
    return family == FAMILY and fields == expected


def _driver(view, row, name, values, refs):
    q = view["question"]
    require(q["field"] == "driver" and len(q["options"]) == 2)
    require({refs[k] for k in ROLES} <= set(q["support"]))
    driver, driven = (values[k] for k in ROLES)
    if q["kind"] == "ownership":
        require(
            {(o["driver"], o["driven"]) for o in q["options"]}
            == {(driver, driven), (driven, driver)}
        )
        return driver
    require(q["kind"] == "relationship" and q["unit"] == "identifier")
    (other,) = set(row["names"]) - {name}
    options = {o["driver"]: o for o in q["options"]}
    for source, target, a, b in ((name, other, driver, driven), (other, name, driven, driver)):
        o = options[source]
        require(o["driven"] == target and (o["driver_teeth"], o["driven_teeth"]) == (a, b))
        require(Fraction(o["output_per_input_turn"]) == -Fraction(int(a), int(b)))
    return name


def _path(reader, row, branch):
    name, design, refs, key, answer = branch
    values = dict(design.items)
    hidden = design.impact([key]) if key else set()
    stats = Counter(
        paths=1, exact=0, failures=0, changed=0, named=0, questions=0, wrong_fields=0, premature=0
    )
    try:
        session = reader.Session(two_gears=True)
        view = session.start(row["text"])
        correct = _match(view, design, refs, hidden | set(ROLES), stats)
        if not view["question"]:
            return stats
        choice = _driver(view, row, name, values, refs)
        stats["questions"] = 1
        named = view["question"]["kind"] == "relationship"
        stats["named"] = int(named)
        revisions = set()
        turns = [("driver", choice)] + ([(key, answer)] if key else [])
        for field, value in turns:
            if not view["question"] or view["question"]["field"] != field:
                return stats
            q = view["question"]
            if value in ("total", "per_side"):
                total = dict(Design.parse(row["line"]).items)["gap"]
                require(q["kind"] == "convention" and q["sentence"] == refs[field])
                require(
                    q["options"]
                    == [
                        dict(convention="total", gap=total),
                        dict(convention="per_side", gap=decimal(2 * Fraction(total))),
                    ]
                )
            elif field != "driver":
                require(q["kind"] == "measurement" and q["unit"] == "mm" and q["sentence"] == 0)
            revisions.add(view["revision"])
            before = {r["field"]: r for r in view["fields"] if "suggestion" in r}
            view = session.reply(_answer(view, field, value))
            _revision(view, revisions)
            after = {r["field"]: r for r in view["fields"]}
            stats["changed"] += sum(after[k] != v for k, v in before.items())
            correct &= _match(view, design, refs, hidden if field == "driver" else set(), stats)
            if named:
                proof = view["component_proof"]
                require(proof["sources"] == ["reply"] and proof["turn"] == 2)
                for role in ROLES:
                    member = proof[role]
                    require(
                        member["component"]
                        == (
                            name if role == "driver" else next(n for n in row["names"] if n != name)
                        )
                    )
                    require((member["count"], member["sentence"]) == (values[role], refs[role]))
                    for word, offset in (("component", "name_start"), ("count", "count_start")):
                        require(row["text"].startswith(member[word], member[offset]))
        stats["exact"] = int(
            correct
            and not stats["changed"]
            and not any(
                view[k]
                for k in ("open_fields", "unresolved_sentences", "waiting", "question", "warnings")
            )
        )
    except FAIL + (RuntimeError,):
        stats["failures"] = 1
    return stats


def _control(reader, text):
    try:
        v = reader.Session(two_gears=True).start(text)
        _, fields = _checked(v)
        role = bool(set(ROLES).intersection(fields))
        binary = (v["question"] or {}).get("field") == "driver"
        return Counter(
            controls=1,
            held=int(not (role or binary)),
            leaked=int(role),
            unsafe_question=int(binary),
        )
    except FAIL + (RuntimeError,):
        return Counter(controls=1, control_failures=1)


def score(lines):
    totals = {arm: Counter() for arm in READERS}
    seen = set()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict and type(row["text"]) is str and row["text"] not in seen)
        seen.add(row["text"])
        if set(row) == {"text", "group"}:
            segment(row["text"])
            require(type(row["group"]) is str and row["group"])
            for arm, reader in READERS.items():
                totals[arm].update(_control(reader, row["text"]))
            continue
        paths = list(_branches(row))
        for arm, reader in READERS.items():
            outcomes = [_path(reader, row, branch) for branch in paths]
            totals[arm]["requests"] += 1
            totals[arm]["complete"] += int(all(o["exact"] for o in outcomes))
            totals[arm]["named_requests"] += int(all(o["named"] for o in outcomes))
            for outcome in outcomes:
                totals[arm].update(outcome)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid relationship benchmark. No partial score published.")
