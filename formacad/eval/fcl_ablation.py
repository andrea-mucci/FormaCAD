"""Diagnose held fit questions by replacing wording, with oracle information.

This experiment requires labels. It is not a request handler. The resulting
counts must never be treated as performance on the original user language.
No CAD, network or model calls. Output contains only aggregate statistics.
"""

import json
import sys
from collections import Counter

from formacad.fcl.console import unique
from formacad.fcl.fusion import MODELS
from formacad.fcl.ground import segment
from formacad.fcl.intent import LABEL
from formacad.fcl.interpretation import Interpreter
from formacad.fcl.planning import Planner
from formacad.fcl.requirements import QUANTITY
from formacad.fcl.spec import TERM, UNITS, require, wire

from .fcl_choices import references
from .fcl_requirements import target

TITLES = {
    "spindle": "Keyed spindle with one hub and two bearings",
    "transmission": "Transmission with two keyed spur gears on parallel shafts, bearing envelopes and split clips",
}


def conditions(row):
    x = row.copy()
    x.pop("explicit")
    require(x["field"] == "gap")
    _, options = references(x)
    text = x["text"]
    spans = segment(text)
    pos = x["refs"]["gap"]
    cited = spans[pos - 1]
    require(sum(v == pos for v in x["refs"].values()) == 1)
    (amount,) = QUANTITY.finditer(cited.quote)
    gap = "Bore and keyway clearance " + amount[0]
    yield "original", text, x["refs"], options
    yield "fit_only", text[: cited.start] + gap + text[cited.end :], x["refs"], options
    # Deliberately supply correct non-fit information from the *reference*.
    # Do not encode either the intended convention or the target gap.
    design = options["total"]
    f = design.family
    clauses, refs = [TITLES[f]], {}
    for k, v in design.items:
        require(not TERM.fullmatch(v))
        if k == "gap":
            continue
        name = "hub axial width" if f == "spindle" and k == "face" else LABEL[k]
        clauses.append(name + " " + v + (" mm" if UNITS[k] == "mm" else ""))
        refs[k] = len(clauses)
    refs["gap"] = len(clauses) + 1
    for name, last in (("context_only", cited.quote), ("both", gap)):
        yield name, "; ".join([*clauses, last]), refs, options


def check(reader, text, refs, options):
    d = options["total"]
    draft = wire(d.family, dict(d.items), refs) + " end"
    source = segment(text)
    for reply, expected in options.items():
        r = reader()
        q = r.start(text, dict.fromkeys(MODELS, draft), dict.fromkeys(MODELS, "complete"))
        require(q["approved"] is False)
        if q["status"] != "ask":
            return "held" if q["status"] == "hold" else "premature"
        if not (
            target(d.family, "gap", q)
            and set(q.get("options", ())) == set(options)
            and q.get("source", {}).get("index") == refs["gap"]
            and q["source"]["quote"] == source[refs["gap"] - 1].quote
            and all(
                q["effects_mm"][opt]["gap"] == dict(graph.items)["gap"]
                for opt, graph in options.items()
            )
        ):
            return "misplaced"
        out = r.answer(q["key"], reply, {}, {})
        require(out["approved"] is False)
        if out["status"] != "advisory":
            return "incomplete"
        proof = {v["field"]: v["chain"][0] for v in out["proof"]}
        confirmation = out["coverage"].get("basis_confirmation", {})
        if not (
            out["line"] == expected.line
            and proof == {k: vars(source[i - 1]) for k, i in refs.items()}
            and confirmation.get("field") == "gap"
            and confirmation.get("choice") == reply
            and confirmation["source"]["turn"] == 2
        ):
            return "wrong"
    return "both_exact"


def experiment(x):
    return {
        name: {
            arm: check(cls, text, refs, graph)
            for arm, cls in (("prior", Interpreter), ("candidate", Planner))
        }
        for name, text, refs, graph in conditions(x)
    }


def summarize(rows):
    require(rows)
    return {
        arm: {name: Counter(row[name][arm] for row in rows) for name in rows[0]}
        for arm in ("prior", "candidate")
    }


def score(lines):
    rows, seen = [], set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        x = json.loads(raw, object_pairs_hook=unique)
        require(type(x) is dict and x["text"] not in seen)
        seen.add(x["text"])
        rows.append(experiment(x))
    return summarize(rows)


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
        IndexError,
        RecursionError,
    ):
        sys.exit("Invalid panel. No partial score was published.")
