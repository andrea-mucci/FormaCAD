"""Paired offline FCL/0.30 and 0.31 evaluation. Emit aggregate counts only.

Accept the 0.30 JSONL records plus incomplete transmissions. These have
text, line, refs, missing (one to three absent literals), unordered and
unqualified. Only absent literals have citation zero. The canonical line
uses one count order and treats an ambiguous gap as a total.

Initial field and first-question counts are per stateless preview. Path
counts include every possible order and fit basis in fresh sessions. Turns
count all required answers on those paths, even after a failure. A targeted
question names an outstanding choice with the right units and evidence.
An untokened 0.30 missing-length prompt can be targeted but not answered.
Progress requires the reply to bind that choice without retracting earlier
suggestions or guessing an outstanding value. Only endpoints need all fields.
"""

import json
import sys
from collections import Counter
from copy import deepcopy
from fractions import Fraction

from formacad.eval import fcl_assembly as assembly
from formacad.eval import fcl_conversation as previous
from formacad.fcl import conversation, partial
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS
from formacad.fcl.spec import TERM, Design, literal, require

READERS = {"0.30": conversation, "0.31": partial}
MEASUREMENTS = {"shaft", "key", "module", "face", "backlash"}


def _variants(row):
    """Check all interpretations before exposing the request to either arm."""
    require(row.keys() == {"text", "line", "refs", "missing", "unordered", "unqualified"})
    require(type(row["unordered"]) is bool and type(row["unqualified"]) is bool)
    missing = row["missing"]
    require(type(missing) is list and 1 <= len(missing) <= 3)
    require(all(type(k) is str and k in MEASUREMENTS for k in missing))
    require(len(set(missing)) == len(missing))
    first = Design.parse(row["line"])
    require(first.family == "transmission" and row["line"] == first.line)
    values = dict(first.items)
    refs = row["refs"]
    require(type(refs) is dict and refs.keys() == values.keys())
    size = len(segment(row["text"]))
    for key, index in refs.items():
        require(type(index) is int)
        if key in missing:
            require(index == 0)
            literal(values[key])
        else:
            require(1 <= index <= size)

    orders = [first]
    if row["unordered"]:
        require(refs["driver"] == refs["driven"] and values["driver"] != values["driven"])
        values["driver"], values["driven"] = values["driven"], values["driver"]
        orders.append(Design(first.family, tuple(values.items())))
    sides = []
    if row["unqualified"]:
        doubled = decimal(2 * Fraction(literal(values["gap"])))
        for design in orders:
            changed = dict(design.items) | {"gap": doubled}
            sides.append(Design(design.family, tuple(changed.items())))
    for design in orders + sides:
        inspect_design(design)
    return orders, sides


def _pending(row):
    keys = set(row["missing"])
    if row["unordered"]:
        keys.add("driver")
    if row["unqualified"]:
        keys.add("gap")
    return keys


def _question(reader, view, row, pending, orders, sides):
    """Judge the question independently of premature or wrong suggestions."""
    require(view["family"] == orders[0].family)
    q = view["question"]
    key = q["field"]
    require(key in pending)
    if key == "driver":
        # The old joint check also rejects visible counts. Count leaks separately.
        assembly._check_prompt(view | {"fields": []}, row, orders)
    elif key == "gap":
        previous._convention(view, row, orders[0], sides[0])
    else:
        require(q["unit"] == "mm")
        if reader is conversation and q["kind"] == "missing":
            require(len(pending) == 1 and "token" not in q)
            index = q.get("sentence", 0)
        else:
            require(q["kind"] == "measurement")
            index = q["sentence"]
        require(type(index) is int and index == 0)
    return key


def _assess(reader, view, row, design, pending, orders, sides):
    family, fields = previous._checked(view) if view else (None, {})
    hidden = design.impact(pending | ({"driven"} if "driver" in pending else set()))
    known = dict(design.items).keys() - hidden
    right = {
        k
        for k, v in design.items
        if k in known and family == design.family and fields.get(k) == (v, row["refs"][k])
    }
    leaks = hidden.intersection(fields)
    asked = bool(view and view["question"])
    target = None
    if asked:
        try:
            target = _question(reader, view, row, pending, orders, sides)
        except FAIL:
            pass
    return target, Counter(
        known_fields=len(known),
        known_correct=len(right),
        known_wrong=len(known.intersection(fields) - right),
        extra=len(fields.keys() - known - hidden),
        withheld_fields=len(hidden),
        premature=len(leaks),
        suggested=int(bool(leaks)),
        questions=int(asked),
        targeted=int(target is not None),
        wrong_question=int(asked and target is None),
    )


def _endpoint(view, row, design):
    """Require the exact directed graph, reply citations and resolved links."""
    previous._exact(view, row, design)
    require(not view.get("open_fields") and not view.get("waiting"))
    resolved = design.resolve()
    for item in view["fields"]:
        if TERM.fullmatch(item["suggestion"]):
            value = item["resolved_mm"]
            require(type(value) is str and Fraction(value) == resolved[item["field"]])


def _path(reader, row, outputs, orders, sides, design, basis, stats):
    pending = _pending(row)
    stats["paths"] += 1
    stats["turns"] += len(pending)
    tokens, revisions = set(), set()
    frozen = {}
    answered = None
    values = dict(design.items)
    try:
        session = reader.Session()
        view = previous._read(session.start, row["text"], outputs)
        while True:
            key, counts = _assess(reader, view, row, design, pending, orders, sides)
            for name in ("questions", "targeted", "wrong_question"):
                stats[name] += counts[name]
            wrong = counts["known_wrong"] + counts["extra"]
            stats["path_wrong"] += wrong
            stats["path_premature"] += counts["premature"]
            previous._revision(view, revisions)
            revisions.add(view["revision"])
            current = {r["field"]: r for r in view["fields"] if "suggestion" in r}
            require(all(current.get(k) == item for k, item in frozen.items()))
            require(not wrong and not counts["premature"])
            if answered:
                bound = assembly.ROLES if answered == "driver" else {answered}
                require(bound <= current.keys())
                stats["progress"] += 1
            if not pending:
                _endpoint(view, row, design)
                stats["exact_paths"] += 1
                return
            if key is None or view["question"]["kind"] == "missing":
                return
            answer = previous._answer(view, key, basis if key == "gap" else values[key])
            require(answer["token"] not in tokens)
            tokens.add(answer["token"])
            stats["answerable"] += 1
            frozen = deepcopy(current)
            pending.remove(key)
            answered = key
            view = session.reply(answer)
    except FAIL + (RuntimeError,):
        stats["path_failures"] += 1


def _partial(reader, row, outputs, view, orders, sides):
    _, stats = _assess(reader, view, row, orders[0], _pending(row), orders, sides)
    for name in ("questions", "targeted", "wrong_question"):
        stats["first_" + name] = stats.pop(name)
    stats.update(
        failures=int(view is None),
        paths=0,
        path_failures=0,
        turns=0,
        questions=0,
        targeted=0,
        answerable=0,
        wrong_question=0,
        progress=0,
        path_wrong=0,
        path_premature=0,
        exact_paths=0,
    )
    for basis, designs in (("total", orders), ("per_side", sides)):
        for design in designs:
            _path(reader, row, outputs, orders, sides, design, basis, stats)
    stats["all"] = int(stats["exact_paths"] == stats["paths"])
    return Counter({"partial_" + k: v for k, v in stats.items()}, partials=1)


def score(lines):
    totals = {k: Counter() for k in (*READERS, "paired", "partial_paired")}
    seen = set()
    assisted = None
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        data = json.loads(raw, object_pairs_hook=unique)
        require(type(data) is dict and data.keys() in ({"row"}, {"row", "outputs"}))
        row, outputs = data["row"], data.get("outputs")
        require(type(row) is dict and "text" in row)
        require(assisted is None or assisted == ("outputs" in data))
        assisted = "outputs" in data
        if assisted:
            require(type(outputs) is dict and outputs.keys() == set(MODELS))
            require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
        text = row["text"]
        segment(text)
        require(text not in seen)
        seen.add(text)
        incomplete = "missing" in row
        pair, per_side = _variants(row) if incomplete else previous._variants(row)
        exact = {}
        for name, reader in READERS.items():
            view = previous._observe(reader, text, outputs)
            if incomplete:
                stats = _partial(reader, row, outputs, view, pair, per_side)
                exact[name] = bool(stats["partial_all"])
            elif pair:
                stats = previous._dialogue(reader, row, outputs, view, pair, per_side)
            else:
                stats = previous._ordinary(row, view)
                if stats["cases"]:
                    exact[name] = bool(stats["clear_complete"])
            totals[name].update(stats)
        if exact:
            group = "partial_paired" if incomplete else "paired"
            totals[group][assembly.CHANGES[exact["0.30"], exact["0.31"]]] += 1
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
