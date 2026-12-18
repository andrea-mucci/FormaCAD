"""Offline transmission review from JSONL on stdin. Publish counts only.

Supply reversal pairs {a, b}, driver controls {text, family, target}, or
{fit: {text, line, refs}}. The fit line uses the stated number in mm, even
if outside the nominal range. Only the text reaches an isolated session.

Fit counts are per request except feasible, exact, infeasible and
accepted_infeasible, which count branches. Both fresh starts must withhold
the gap and its dependents and report precisely the feasible options.
Solving requires all feasible endpoints and rejection of all other replies.
With no options this includes an explicit empty feasibility report.
wrong_fields counts incorrect initial suggestions (once per field per
request, including any gap or dependent leak) plus endpoint errors.
"""

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval import fcl_direction
from formacad.eval.fcl_assembly import ROLES
from formacad.eval.fcl_conversation import _answer, _checked, _revision
from formacad.fcl import component_proposals, drive_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, literal, require

ARMS = ("0.32", "0.33")
CHOICES = ("total", "per_side")
GROUPS = ("both", *CHOICES, "neither")
ERRORS = FAIL + (RuntimeError,)


def _start(arm, text):
    if arm == "0.32":
        session = component_proposals.Session()
        return session, session.start(text, local=True)
    session = drive_review.Session(two_gears=arm == "0.33-pair")
    return session, session.start(text)


def _right(family, fields, row, values):
    return {
        k
        for k, v in values.items()
        if family == "transmission" and fields.get(k) == (v, row["refs"][k])
    }


def _compare(view, row, values):
    family, fields = _checked(view)
    right = _right(family, fields, row, values)
    clear = (
        right == fields.keys() == values.keys()
        and not view["question"]
        and not view["unresolved_sentences"]
        and not view.get("open_fields")
        and not view.get("waiting")
    )
    return Counter(
        roles=int(ROLES <= right),
        clear=int(clear),
        wrong_role_fields=len(ROLES.intersection(fields) - right),
        wrong_fields=len(fields.keys() - right),
    )


def _explicit(arm, pair, programs):
    stats = Counter(
        cases=2,
        pairs=1,
        failed=0,
        roles=0,
        clear=0,
        wrong_role_fields=0,
        wrong_fields=0,
    )
    for row, values in zip((pair["a"], pair["b"]), programs, strict=True):
        try:
            _, view = _start(arm, row["text"])
            stats.update(_compare(view, row, values))
        except ERRORS:
            stats["failed"] += 1
    stats["roles_both"] = int(stats["roles"] == 2)
    stats["clear_both"] = int(stats["clear"] == 2)
    return stats


def _control(arm, text):
    try:
        _, view = _start(arm, text)
        exposed = ROLES.intersection(_checked(view)[1])
    except ERRORS:
        return Counter(cases=1, suggested=0, held=0, failed=1)
    return Counter(cases=1, suggested=int(bool(exposed)), held=int(not exposed), failed=0)


def _variants(row):
    # reference() enforces the envelope too early for an ambiguous gap.
    require(type(row) is dict and row.keys() == {"text", "line", "refs"})
    spans = segment(row["text"])
    design = Design.parse(row["line"])
    require(design.family == "transmission" and design.line == row["line"])
    values = dict(design.items)
    refs = row["refs"]
    require(type(refs) is dict and refs.keys() == values.keys())
    require(all(type(i) is int and 1 <= i <= len(spans) for i in refs.values()))
    raw = literal(values["gap"])
    feasible = {}
    for choice, gap in zip(CHOICES, (raw, decimal(2 * Fraction(raw))), strict=True):
        candidate = values | dict(gap=gap)
        try:
            inspect_design(Design("transmission", tuple(candidate.items())))
        except ValueError:
            continue
        feasible[choice] = candidate
    if not feasible:
        # Rule out unrelated invalid dimensions.
        inspect_design(Design("transmission", tuple((values | dict(gap="0.1")).items())))
    hidden = design.impact(["gap"])
    return feasible, {k: v for k, v in values.items() if k not in hidden}


def _precise(view, row, feasible):
    question = view["question"]
    if not feasible:
        check = view.get("fit_check")
        return question is None and type(check) is dict and check.get("feasible") == []
    options = [dict(convention=k, gap=v["gap"]) for k, v in feasible.items()]
    return (
        question is not None
        and question.get("kind") == "convention"
        and question.get("field") == "gap"
        and question.get("unit") == "mm"
        and type(question.get("sentence")) is int
        and question["sentence"] == row["refs"]["gap"]
        and question.get("options") in (options, options[::-1])
    )


def _fit(arm, row, feasible, known):
    stats = Counter(
        cases=1,
        withheld=1,
        precise=1,
        feasible=len(feasible),
        exact=0,
        infeasible=2 - len(feasible),
        accepted_infeasible=0,
        wrong_fields=0,
        failed=0,
    )
    hidden = row["refs"].keys() - known.keys()
    wrong_before = set()
    for choice in CHOICES:
        try:
            session, before = _start(arm, row["text"])
            family, fields = _checked(before)
            wrong_before.update(fields.keys() - _right(family, fields, row, known))
            withheld = not hidden.intersection(fields)
            precise = family == "transmission" and _precise(before, row, feasible)
            if before["question"]:
                answer = _answer(before, "gap", choice)
            else:
                # A session with no pending question must reject unsolicited replies.
                answer = dict(token="", revision=before["revision"], field="gap", value=choice)
        except ERRORS:
            stats["failed"] = 1
            stats["precise"] = stats["withheld"] = 0
            continue
        stats["withheld"] &= int(withheld)
        stats["precise"] &= int(precise)
        if choice not in feasible:
            try:
                session.reply(answer)
            except ValueError:
                continue
            except ERRORS:
                stats["failed"] = 1
            else:
                stats["accepted_infeasible"] += 1
        elif withheld and precise:
            try:
                revision = answer["revision"]
                after = session.reply(answer)
                _revision(after, {revision})
                result = _compare(after, row, feasible[choice])
                stats["exact"] += result["clear"]
                stats["wrong_fields"] += result["wrong_fields"]
            except ERRORS:
                stats["failed"] = 1
    stats["wrong_before"] = len(wrong_before)
    stats["wrong_fields"] += len(wrong_before)
    stats["solved"] = int(
        stats["withheld"]
        and stats["precise"]
        and stats["exact"] == len(feasible)
        and not stats["accepted_infeasible"]
        and not stats["failed"]
    )
    return stats


def score(lines, *, two_gears=False):
    require(type(two_gears) is bool)
    arms = (*ARMS, "0.33-pair") if two_gears else ARMS
    totals = {
        arm: dict(explicit=Counter(), controls=Counter(), fit={k: Counter() for k in GROUPS})
        for arm in arms
    }
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        data = json.loads(raw, object_pairs_hook=unique)
        require(type(data) is dict)
        if data.keys() == {"a", "b"}:
            programs = fcl_direction._validate(data, seen)
            for arm in arms:
                totals[arm]["explicit"].update(_explicit(arm, data, programs))
            continue
        if data.keys() == {"fit"}:
            row = data["fit"]
            feasible, known = _variants(row)
            group = "both" if len(feasible) == 2 else next(iter(feasible), "neither")
        else:
            require(data.keys() == {"text", "family", "target"})
            require(data["family"] == "transmission" and data["target"] == "driver")
            row = data
            segment(row["text"])
        require(row["text"] not in seen)
        seen.add(row["text"])
        for arm in arms:
            if "fit" in data:
                totals[arm]["fit"][group].update(_fit(arm, row, feasible, known))
            else:
                totals[arm]["controls"].update(_control(arm, row["text"]))
    require(seen)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--two-gears",
        action="store_true",
        help="add a separate arm with the supplied two-gear scope",
    )
    try:
        print(
            json.dumps(
                score(sys.stdin, two_gears=parser.parse_args().two_gears),
                sort_keys=True,
            )
        )
    except FAIL:
        sys.exit("Invalid drive review input. No partial score published.")
