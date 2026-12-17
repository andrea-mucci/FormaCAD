"""Audit one-turn measurement questions on supplied, local synthetic cases.

A prepared draft always uses the smaller interpretation before the reply.
It is identical for both readers and the incompatible variant. Releasing
the nominal program without asking is an error, even if it matches the label.
"""

import json
import re
import sys
from collections import Counter
from fractions import Fraction

from formacad.fcl.console import unique
from formacad.fcl.evidence_check import decimal
from formacad.fcl.fusion import MODELS
from formacad.fcl.ground import segment
from formacad.fcl.interpretation import Interpreter
from formacad.fcl.spec import Design, envelope, require, wire
from formacad.fcl.verifier import Semantic

from .fcl_pairs import reference


def references(case):
    require(set(case) == {"text", "line", "refs", "adversary", "field", "reply"})
    d, _ = reference({k: case[k] for k in ("text", "line", "refs")})
    k, reply = case["field"], case["reply"]
    options = ("total", "per side") if k == "gap" else ("diameter", "radius")
    require(reply in options and k in {"gap", "diameter", "bore", "seat", "shaft", "hub"})
    cited = segment(case["text"])[case["refs"][k] - 1]
    (quantity,) = re.findall(r"(?<![.\d])([0-9]+(?:\.[0-9]+)?)\s*(mm|cm)\b", cited.quote)
    base = Fraction(quantity[0]) * (10 if quantity[1] == "cm" else 1)
    graph = {}
    for factor, option in enumerate(options, 1):
        fields = dict(d.items) | {k: decimal(base * factor)}
        g = Design.parse(wire(d.family, fields))
        envelope(g)
        graph[option] = g
    first = graph[options[0]]
    draft = wire(d.family, dict(first.items), case["refs"]) + " end"
    require(graph[reply] == d and set(case["refs"]) == set(dict(d.items)))
    segment(case["adversary"])
    return draft, graph


def trial(case, reader):
    draft, graph = references(case)
    field, reply = case["field"], case["reply"]

    def begin(text):
        r = reader()
        z = r.start(text, dict.fromkeys(MODELS, draft), dict.fromkeys(MODELS, "complete"))
        require(z["approved"] is False)
        return r, z

    rev, question = begin(case["text"])
    _, negative = begin(case["adversary"])
    row = dict(
        first=question["status"], adversary=negative["status"], solved=False, invalid=0, blocked=0
    )
    if question["status"] != "ask":
        return row
    if not (
        question.get("field") == field
        and set(question.get("options", ())) == set(graph)
        and "line" not in question
        and question.get("question")
        and question.get("owner")
        and question.get("source", {}).get("index") == case["refs"][field]
    ):
        row["first"] = "misplaced"
        return row

    def send(r, q, value=reply, key=None, revision="new"):
        z = r.answer(q["key"] if key is None else key, value, {}, {}, revision)
        require(z["approved"] is False)
        return z

    answer = send(rev, question)
    outcome = answer["status"]
    if outcome == "advisory":
        trace = {r["field"]: r["chain"][0] for r in answer["proof"]}
        spans = segment(case["text"])
        cited = set(trace) == set(case["refs"]) and all(
            trace[k] == vars(spans[i - 1]) for k, i in case["refs"].items()
        )
        confirmed = answer["coverage"].get("basis_confirmation", {})
        row["solved"] = bool(
            cited
            and answer["line"] == case["line"]
            and confirmed.get("choice") == reply
            and confirmed.get("field") == field
            and confirmed.get("source", {}).get("turn") == 2
        )
        outcome = "exact" if row["solved"] else "wrong"
    row["answer"] = outcome
    # A replay, a stale revision, a foreign key, a mixed edit and an
    # undisplayed number must all leave the session closed.
    results = [send(rev, question)]
    for args in (
        dict(revision="expired"),
        dict(key="foreign"),
        dict(value=reply + " and add a drain"),
        dict(value="22 mm"),
    ):
        r, q = begin(case["text"])
        results.append(send(r, q, **args))
        results.append(send(r, q))
    row["invalid"] = len(results)
    row["blocked"] = sum(z["status"] == "hold" for z in results)
    return row


def summarize(rows):
    return dict(
        cases=len(rows),
        solved=sum(r["solved"] for r in rows),
        blocked=sum(r["blocked"] for r in rows),
        invalid=sum(r["invalid"] for r in rows),
        **{k: Counter(r[k] for r in rows if k in r) for k in ("first", "answer", "adversary")},
    )


def score(lines):
    results = {"prior": [], "candidate": []}
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        case = json.loads(raw, object_pairs_hook=unique)
        for text in (case["text"], case["adversary"]):
            require(text not in seen)
            seen.add(text)
        for arm, reader in (("prior", Semantic), ("candidate", Interpreter)):
            results[arm].append(trial(case, reader))
    require(seen)
    return {k: summarize(rows) for k, rows in results.items()}


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RecursionError,
        AttributeError,
        ArithmeticError,
    ):
        sys.exit("Invalid panel. No partial score was published.")
