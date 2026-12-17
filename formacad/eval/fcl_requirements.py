"""Private JSONL in, aggregate counts out. No models, prompts or CAD calls.

A fit triplet consists of an ambiguous text, an explicit control and an
incompatible control. A missing measurement pair has no simulated proposals.
"""

import argparse
import json
import sys
from collections import Counter

from formacad.fcl.console import unique
from formacad.fcl.fusion import MODELS
from formacad.fcl.ground import segment
from formacad.fcl.interpretation import Interpreter
from formacad.fcl.obligations import OWNERS
from formacad.fcl.operations import SCHEMA
from formacad.fcl.planning import Planner
from formacad.fcl.requirements import inspect
from formacad.fcl.spec import UNITS, Design, require

from .fcl_choices import references, trial
from .fcl_pairs import outcome, reference
from .fcl_pairs import score as pair_score


def target(family, k, q):
    (op,) = [node.object for node in SCHEMA[family] if k in node.fields.split()]
    return (
        q.get("operation") == op
        and q.get("owner") == OWNERS[family][k]
        and q.get("field") == k
        and q.get("unit") == UNITS[k]
        and "line" not in q
        and bool(q.get("question"))
    )


def fits(x, reader):
    case = x.copy()
    explicit = case.pop("explicit")
    require(case["field"] == "gap")
    draft, graphs = references(case)
    f = graphs["total"].family
    good = dict(text=explicit, line=x["line"], refs=x["refs"])
    _, nominal = reference(good)
    require(len(segment(explicit)) == len(segment(x["text"])) == len(segment(x["adversary"])))
    row = trial(case, reader)
    row["explicit"] = outcome(explicit, nominal, good, reader)
    if row["first"] == "ask":
        q = reader().start(
            x["text"], dict.fromkeys(MODELS, draft), dict.fromkeys(MODELS, "complete")
        )
        source = segment(x["text"])[x["refs"]["gap"] - 1]
        if not (
            target(f, "gap", q)
            and q["source"]["quote"] == source.quote
            and all(
                q["effects_mm"][opt]["gap"] == dict(graph.items)["gap"]
                for opt, graph in graphs.items()
            )
        ):
            row.update(first="misplaced", solved=False)
        else:
            other = "total" if x["reply"] == "per side" else "per side"
            alt = trial(dict(case, reply=other, line=graphs[other].line), reader)
            row["alternate"] = alt.get("answer", alt["first"])
            row["blocked"] += alt["blocked"]
            row["invalid"] += alt["invalid"]
    row["passed"] = (
        row["solved"]
        and row.get("alternate") == "exact"
        and row["explicit"] == "exact"
        and row["adversary"] == "hold"
        and row["invalid"] == row["blocked"]
    )
    return row


def omission(x, reader):
    require(set(x) == {"text", "line", "refs", "reply", "field", "multiple"})
    k, reply = x["field"], x["reply"]
    original = segment(x["text"])
    n = len(original) + 1
    (answer,) = segment(reply, 2, n)
    d, _ = reference(dict(text=x["text"] + "; " + reply, line=x["line"], refs=x["refs"]))
    require(UNITS[k] == "mm" and x["refs"][k] == n)
    require(all(i < n for field, i in x["refs"].items() if field != k))
    segment(x["multiple"])
    r = reader()
    q = r.start(x["text"], {}, {})
    negative = reader().start(x["multiple"], {}, {})
    require(q["approved"] is negative["approved"] is False)
    row = dict(
        first=q["status"],
        adversary=negative["status"],
        solved=False,
        passed=False,
        invalid=0,
        blocked=0,
    )
    if q["status"] != "ask":
        return row
    if not target(d.family, k, q) or q.get("guidance", {}).get("field") != k:
        return dict(row, first="misplaced")
    out = r.answer(q["key"], reply, {}, {})
    require(out["approved"] is False)
    row["answer"] = out["status"]
    if out["status"] == "advisory":
        all_spans = original + [answer]
        proof = {u["field"]: u["chain"][0] for u in out["proof"]}
        row["solved"] = out["line"] == x["line"] and proof == {
            f: vars(all_spans[i - 1]) for f, i in x["refs"].items()
        }
        row["answer"] = "exact" if row["solved"] else "wrong"
    invalid = [r.answer(q["key"], reply, {}, {})]
    for value, revision in ((reply, "stale"), (reply + " and add a drain", "new")):
        r = reader()
        key = r.start(x["text"], {}, {})["key"]
        invalid.append(r.answer(key, value, {}, {}, revision))
        invalid.append(r.answer(key, reply, {}, {}))
    row["invalid"] = len(invalid)
    row["blocked"] = sum(a["status"] == "hold" and a["approved"] is False for a in invalid)
    row["passed"] = (
        row["solved"] and row["adversary"] == "hold" and row["invalid"] == row["blocked"]
    )
    return row


def evaluate(case):
    is_fit = "explicit" in case
    fn = fits if is_fit else omission
    row = {name: fn(case, cls) for name, cls in (("prior", Interpreter), ("candidate", Planner))}
    row["family"] = Design.parse(case["line"]).family
    try:
        plan = inspect(case["text"])
        expected = case["field"]
        if is_fit:
            hits = plan.unresolved
            row["identified"] = (
                len(hits) == 1
                and hits[0]["field"] == expected
                and hits[0]["sources"] == [case["refs"][expected]]
                and plan.family == row["family"]
            )
        else:
            unbound = {k for k, q in plan.fields.items() if q["state"] != "assignment"}
            row["identified"] = unbound == {expected} and plan.family == row["family"]
    except ValueError:
        row["identified"] = False
    return row


def summary(rows):
    out = dict(cases=len(rows), identified=sum(z["identified"] for z in rows))
    for arm in ("prior", "candidate"):
        scores = [z[arm] for z in rows]
        out[arm] = {
            k: sum(r[k] for r in scores) for k in ("solved", "passed", "blocked", "invalid")
        }
        for k in ("first", "answer", "alternate", "explicit", "adversary"):
            out[arm][k] = Counter(r[k] for r in scores if k in r)
        out[arm]["passed_by_family"] = Counter(z["family"] for z in rows if z[arm]["passed"])
    out["wins"] = sum(z["candidate"]["passed"] and not z["prior"]["passed"] for z in rows)
    out["losses"] = sum(z["prior"]["passed"] and not z["candidate"]["passed"] for z in rows)
    return out


def score(lines):
    seen = set()
    rows = {"fits": [], "omissions": []}
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 32768)
        x = json.loads(line, object_pairs_hook=unique)
        require(type(x) is dict)
        for k in ("text", "explicit", "adversary") if "explicit" in x else ("text", "multiple"):
            require(x[k] not in seen)
            seen.add(x[k])
        rows["fits" if "explicit" in x else "omissions"].append(evaluate(x))
    require(seen)
    return {k: summary(v) for k, v in rows.items() if v}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", action="store_true", help="read operation and relationship pairs for 0.21"
    )
    args = parser.parse_args()
    try:
        counts = pair_score(sys.stdin, Planner) if args.pairs else score(sys.stdin)
        print(json.dumps(counts, sort_keys=True))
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
