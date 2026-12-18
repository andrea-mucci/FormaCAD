"""Offline assembly review. Read frozen JSONL records and publish counts only.

Each record contains row and outputs. A row is {text, line, refs}, a negative
control {text, family, target}, or {text, line, refs, swap: true}. The last
has two valid interpretations and is never scored as a single-answer case.
For each paired tally a gain means the full 0.29 review alone is exact.
Replay counts cover initial reads on all rows, excluding simulated replies.
Each swap contributes two reply opportunities even when no question is asked.
"""

import json
import sys
from collections import Counter

from formacad.eval.fcl_dimensions import _predictions
from formacad.eval.fcl_pairs import reference
from formacad.eval.fcl_parametric import compare
from formacad.fcl import assembly_review, cited_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS
from formacad.fcl.spec import FIELDS, Design, require

ARMS = ("0.28", "rules", "0.29", "staged")
ROLES = {"driver", "driven"}
CHANGES = {
    (True, True): "both",
    (False, True): "gain",
    (True, False): "loss",
    (False, False): "neither",
}


def _checked(view):
    family, fields = _predictions(view)
    require(len({f["field"] for f in view["fields"]}) == len(view["fields"]))
    require(all(type(v) is str and type(i) is int for v, i in fields.values()))
    require("question" in view and "unresolved_sentences" in view)
    return family, fields


def _observe(text, outputs):
    reads = []

    def read(name):
        require(name in MODELS)
        reads.append(name)
        return outputs[name]

    def staged():
        view, channels = assembly_review.staged(text, read)
        require(tuple(reads) == channels and len(set(reads)) == len(reads))
        return view

    records = {}
    for name, reader in (
        ("0.28", lambda: cited_review.review(text, outputs)),
        ("rules", lambda: assembly_review.review(text)),
        ("0.29", lambda: assembly_review.review(text, outputs)),
        ("staged", staged),
    ):
        try:
            view = reader()
            _checked(view)
        except FAIL:
            view = None
        records[name] = view
    return records, tuple(reads)


def observe(text, outputs):
    """Return all four independent first views, without looking at references."""
    return _observe(text, outputs)[0]


def _validate(row):
    if row.keys() == {"text", "family", "target"}:
        require(type(row["family"]) is str and row["family"] in FIELDS)
        require(row["target"] in FIELDS[row["family"]])
        return
    require(row.keys() in ({"text", "line", "refs"}, {"text", "line", "refs", "swap"}))
    require(
        type(row["refs"]) is dict
        and row["refs"].keys() == set(FIELDS[Design.parse(row["line"]).family])
    )
    if "swap" not in row:
        return  # compare validates the canonical graph and all citation ranges
    require(row["swap"] is True)
    first, _ = reference({k: row[k] for k in ("text", "line", "refs")})
    values = dict(first.items)
    refs = row["refs"]
    require(ROLES <= values.keys() and refs["driver"] == refs["driven"])
    require(values["driver"] != values["driven"])
    values["driver"], values["driven"] = values["driven"], values["driver"]
    other = Design(first.family, tuple(values.items()))
    for design in (first, other):
        inspect_design(design)
    return first, other


def _check_prompt(view, row, pair):
    family, fields = _checked(view)
    require(family == pair[0].family and not ROLES.intersection(fields))
    q = view["question"]
    require(q["kind"] == "ownership" and q["field"] == "driver" and q["affected"] == ["driven"])
    require(q["owner"] == "input gear" and q["unit"] == "count")
    require(type(q["sentence"]) is int and q["sentence"] == row["refs"]["driver"])
    expected = [{k: v for k, v in d.items if k in ROLES} for d in pair]
    require(q["options"] == expected or q["options"] == expected[::-1])


def _swap(name, view, row, pair, outputs, reads):
    fields = _predictions(view)[1] if view else {}
    stats = Counter(
        swaps=1,
        swap_failures=int(view is None),
        swap_suggested=int(bool(ROLES.intersection(fields))),
        swap_questions=int(bool(view and view["question"])),
        swap_targeted=0,
        swap_replies=2,
        swap_exact_replies=0,
        swap_both=0,
    )
    if name == "0.28" or not stats["swap_questions"]:
        return stats
    try:
        _check_prompt(view, row, pair)
    except FAIL:
        stats["swap_wrong_question"] = 1
        return stats
    stats["swap_targeted"] = 1
    # Freeze the staged evidence available at the time of the question.
    if name == "staged":
        outputs = {m: outputs[m] if m in reads else "[]" for m in MODELS} if reads else None
    elif name == "rules":
        outputs = None
    for design in pair:
        try:
            session = assembly_review.Session()
            before = (
                session.start(row["text"], outputs)
                if outputs is not None
                else session.start(row["text"])
            )
            _check_prompt(before, row, pair)
            after = session.reply(
                dict(
                    token=before["question"]["token"],
                    revision=before["revision"],
                    field="driver",
                    value=dict(design.items)["driver"],
                )
            )
            truth = {k: (v, row["refs"][k]) for k, v in design.items}
            require(_checked(after) == (design.family, truth))
            require(after["question"] is None and not after["unresolved_sentences"])
        except FAIL:
            continue
        stats["swap_exact_replies"] += 1
    stats["swap_both"] = int(stats["swap_exact_replies"] == 2)
    return stats


def _replay(full, staged, reads):
    """Compare suggestions including citations, plus question and unresolved list."""
    counts = Counter(rows=1, reads=len(reads))
    counts[f"reads_{len(reads)}"] += 1
    for name in reads:
        counts["model_" + name] += 1
    different = False
    for key in ("fields", "question", "unresolved_sentences"):
        a, b = [v and (_predictions(v) if key == "fields" else v[key]) for v in (full, staged)]
        counts[key + "_different"] += int(a != b)
        different |= a != b
    counts["different"] += int(different)
    return counts


def score(lines):
    totals = {k: Counter() for k in (*ARMS, "paired", "vs_rules", "vs_staged", "replay")}
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        data = json.loads(raw, object_pairs_hook=unique)
        require(type(data) is dict and data.keys() == {"row", "outputs"})
        row, outputs = data["row"], data["outputs"]
        require(type(row) is dict and "text" in row)
        require(type(outputs) is dict and outputs.keys() == set(MODELS))
        require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
        text = row["text"]
        segment(text)
        require(text not in seen)
        seen.add(text)
        pair = _validate(row)
        records, reads = _observe(text, outputs)
        totals["replay"].update(_replay(records["0.29"], records["staged"], reads))
        exact = {}
        for name, view in records.items():
            if pair:
                totals[name].update(_swap(name, view, row, pair, outputs, reads))
                continue
            family, fields = _predictions(view) if view else (None, {})
            stats = compare(row, family, fields)
            prefix = "control_" if stats["controls"] else ""
            stats[prefix + "failures"] = int(view is None)
            stats[prefix + "questions"] = int(bool(view and view["question"]))
            stats[prefix + "unresolved"] = int(bool(view and view["unresolved_sentences"]))
            if stats["cases"]:
                exact[name] = bool(stats["complete"])
                stats["clear_complete"] = int(
                    exact[name] and not stats["questions"] and not stats["unresolved"]
                )
                stats["full_but_wrong"] = int(len(fields) == len(row["refs"]) and not exact[name])
                stats["errors"] = stats["literal_wrong"] + stats["link_wrong"] + stats["extra"]
            totals[name].update(stats)
        if exact:
            for arm, group in (("0.28", "paired"), ("rules", "vs_rules"), ("staged", "vs_staged")):
                totals[group][CHANGES[exact[arm], exact["0.29"]]] += 1
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
