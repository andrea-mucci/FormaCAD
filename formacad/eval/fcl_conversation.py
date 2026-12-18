"""Paired offline FCL/0.29 and 0.30 reviews. Emit aggregate counts only.

JSONL records contain row and optional outputs. Use the same evidence mode
throughout: rules only, or all three frozen interpreter responses. In addition
to FCL/0.29 rows, a dual row has text, line, refs and dual=true. Its canonical
transmission specifies one ordering and treats the stated gap as a total.

Ordinary gains and losses require clear, exact cited graphs. Each swap has
two possible replies. Each dual has two ownership replies and four complete
paths, even when a reader fails or asks nothing. Both fresh sessions for an
ordering must pass a stage to credit that stage for the ordering.
"""

import json
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval import fcl_assembly as assembly
from formacad.eval.fcl_parametric import compare
from formacad.fcl import assembly_review, conversation
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS
from formacad.fcl.spec import Design, literal, require

READERS = {"0.29": assembly_review, "0.30": conversation}


def _variants(row):
    if "dual" not in row:
        return assembly._validate(row), None
    require(row.keys() == {"text", "line", "refs", "dual"} and row["dual"] is True)
    base = {k: row[k] for k in ("text", "line", "refs")}
    # The swap validator checks the canonical graph, citations, shared count
    # sentence, distinct tooth counts and nominal geometry in both orders.
    pair = assembly._validate(base | dict(swap=True))
    require(pair[0].family == "transmission")
    gap = literal(dict(pair[0].items)["gap"])
    doubled = decimal(2 * Fraction(gap))
    per_side = []
    for design in pair:
        values = dict(design.items) | dict(gap=doubled)
        other = Design(design.family, tuple(values.items()))
        inspect_design(other)
        per_side.append(other)
    return pair, per_side


def _checked(view):
    family, fields = assembly._checked(view)
    question = view["question"]
    require(question is None or (type(question) is dict and question))
    require(type(view["unresolved_sentences"]) is list)
    return family, fields


def _read(method, text, outputs):
    # A reader's local changes must not affect the other arm or a later path.
    return method(text, None if outputs is None else outputs.copy())


def _observe(reader, text, outputs):
    try:
        view = _read(reader.review, text, outputs)
        _checked(view)
        return view
    except FAIL + (RuntimeError,):
        return None


def _ordinary(row, view):
    family, fields = _checked(view) if view else (None, {})
    stats = compare(row, family, fields)
    prefix = "control_" if stats["controls"] else ""
    stats[prefix + "failures"] = int(view is None)
    stats[prefix + "questions"] = int(bool(view and view["question"]))
    stats[prefix + "unresolved"] = int(bool(view and view["unresolved_sentences"]))
    if stats["cases"]:
        stats["clear_complete"] = int(
            stats["complete"] and not stats["questions"] and not stats["unresolved"]
        )
        stats["full_but_wrong"] = int(len(fields) == len(row["refs"]) and not stats["complete"])
        stats["errors"] = stats["literal_wrong"] + stats["link_wrong"] + stats["extra"]
    return stats


def _exact(view, row, design, withheld=()):
    truth = {k: (v, row["refs"][k]) for k, v in design.items if k not in withheld}
    require(_checked(view) == (design.family, truth))
    if not withheld:
        require(view["question"] is None and not view["unresolved_sentences"])


def _ownership(view, row, pair, hidden):
    assembly._check_prompt(view, row, pair)
    if hidden:
        _exact(view, row, pair[0], hidden | assembly.ROLES)


def _convention(view, row, total, per_side):
    q = view["question"]
    require(q["kind"] == "convention" and q["field"] == "gap" and q["unit"] == "mm")
    require(type(q["sentence"]) is int and q["sentence"] == row["refs"]["gap"])
    expected = [
        dict(convention="total", gap=dict(total.items)["gap"]),
        dict(convention="per_side", gap=dict(per_side.items)["gap"]),
    ]
    require(q["options"] == expected or q["options"] == expected[::-1])


def _answer(view, field, value):
    token, revision = view["question"]["token"], view["revision"]
    require(type(token) is str and token and type(revision) is str and revision)
    return dict(token=token, revision=revision, field=field, value=value)


def _revision(view, previous):
    revision = view["revision"]
    require(type(revision) is str and revision and revision not in previous)


def _path(reader, row, outputs, pair, index, per_side, choice):
    """Replay the entire prefix independently for each possible final answer."""
    total = pair[index]
    hidden = total.impact(["gap"]) if per_side else set()
    stages = set()
    try:
        session = reader.Session()
        start = _read(session.start, row["text"], outputs)
        _ownership(start, row, pair, hidden)
        first = _answer(start, "driver", dict(total.items)["driver"])
        revisions = {first["revision"]}
        after = session.reply(first.copy())
        _revision(after, revisions)
        if per_side:
            if hidden.intersection(_checked(after)[1]):
                stages.add("after_gap_suggested")
            _exact(after, row, total, hidden)
            stages.add("ownership_exact")
            if not after["question"]:
                return stages
            stages.add("convention_questions")
            _convention(after, row, total, per_side[index])
            second = _answer(after, "gap", choice)
            require(second["token"] != first["token"])
            stages.add("convention_targeted")
            revisions.add(second["revision"])
            after = session.reply(second)
            _revision(after, revisions)
        expected = per_side[index] if choice == "per_side" else total
        _exact(after, row, expected)
        stages.add("exact")
    except FAIL + (RuntimeError,):
        pass
    return stages


def _dialogue(reader, row, outputs, view, pair, per_side):
    fields = _checked(view)[1] if view else {}
    hidden = pair[0].impact(["gap"]) if per_side else set()
    stats = Counter(
        failures=int(view is None),
        suggested=int(bool(assembly.ROLES.intersection(fields))),
        questions=int(bool(view and view["question"])),
        targeted=0,
    )
    if per_side:
        stats.update(
            ownership_replies=2,
            ownership_exact=0,
            gap_suggested=int(bool(hidden.intersection(fields))),
            after_gap_suggested=0,
            convention_questions=0,
            convention_targeted=0,
            paths=4,
            exact_paths=0,
            all=0,
        )
        prefix = "dual"
    else:
        stats.update(replies=2, exact_replies=0, both=0)
        prefix = "swap"
    if stats["questions"]:
        try:
            _ownership(view, row, pair, hidden)
            stats["targeted"] = 1
        except FAIL:
            stats["wrong_question"] = 1
    if stats["targeted"]:
        for index in range(2):
            if per_side:
                paths = [
                    _path(reader, row, outputs, pair, index, per_side, choice)
                    for choice in ("total", "per_side")
                ]
                for key in ("ownership_exact", "convention_questions", "convention_targeted"):
                    stats[key] += int(all(key in path for path in paths))
                stats["after_gap_suggested"] += int(any("after_gap_suggested" in p for p in paths))
                stats["exact_paths"] += sum("exact" in path for path in paths)
            else:
                path = _path(reader, row, outputs, pair, index, None, None)
                stats["exact_replies"] += int("exact" in path)
        if per_side:
            stats["all"] = int(stats["exact_paths"] == 4)
        else:
            stats["both"] = int(stats["exact_replies"] == 2)
    result = Counter({prefix + "_" + k: v for k, v in stats.items()})
    result[prefix + "s"] = 1
    return result


def score(lines):
    totals = {k: Counter() for k in (*READERS, "paired")}
    seen = set()
    assisted = None
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        data = json.loads(raw, object_pairs_hook=unique)
        require(type(data) is dict and data.keys() in ({"row"}, {"row", "outputs"}))
        row, outputs = data["row"], data.get("outputs")
        require(type(row) is dict and "text" in row)
        require(assisted is None or assisted == (outputs is not None))
        assisted = outputs is not None
        if assisted:
            require(type(outputs) is dict and outputs.keys() == set(MODELS))
            require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
        text = row["text"]
        segment(text)
        require(text not in seen)
        seen.add(text)
        pair, per_side = _variants(row)
        exact = {}
        for name, reader in READERS.items():
            view = _observe(reader, text, outputs)
            if pair:
                stats = _dialogue(reader, row, outputs, view, pair, per_side)
            else:
                stats = _ordinary(row, view)
                if stats["cases"]:
                    exact[name] = bool(stats["clear_complete"])
            totals[name].update(stats)
        if exact:
            totals["paired"][assembly.CHANGES[exact["0.29"], exact["0.30"]]] += 1
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
