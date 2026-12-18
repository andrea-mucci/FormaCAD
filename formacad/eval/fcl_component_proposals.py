"""Aggregate offline FCL/0.32 component proposal replay from JSONL on stdin.

Each item contains row and proposals. Supply raw strings for 14, 12 and 27,
including failed generations. Each line contains either one item or a pair
{a, b} of items with reversed transmission roles. Only singles may be controls.

Cases count ordinary descriptions, including both sides of each pair. A role
requires the exact tooth count and its sentence. Proofs count reader reports,
independently of correctness. A hold is a valid view exposing neither role.
Control metrics are separate. A paired gain means success only in the named
arm compared with 0.31. No model calls, CAD execution or per-request output.
"""

import json
import sys
from collections import Counter

from formacad.eval import fcl_assembly as assembly
from formacad.eval import fcl_direction as direction
from formacad.eval.fcl_conversation import _checked
from formacad.eval.fcl_pairs import reference
from formacad.fcl import component_proposals, partial
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS
from formacad.fcl.spec import require

ARMS = ("0.31", "rules", *MODELS, "0.32")
CASE_METRICS = ("roles", "clear", "other_complete")
PAIR_METRICS = ("roles_both", "clear_both")
CONTROL_METRICS = ("control_held",)


def _item(item):
    require(type(item) is dict and item.keys() == {"row", "proposals"})
    row, proposals = item["row"], item["proposals"]
    require(type(proposals) is dict and proposals.keys() == set(MODELS))
    require(all(type(s) is str and len(s) <= 16384 for s in proposals.values()))
    require(type(row) is dict and "text" in row and "swap" not in row)
    assembly._validate(row)
    return row, proposals


def _panel(raw, seen):
    require(type(raw) is str and 0 < len(raw) <= 131072)
    data = json.loads(raw, object_pairs_hook=unique)
    require(type(data) is dict)
    if data.keys() == {"a", "b"}:
        items = {k: _item(data[k]) for k in ("a", "b")}
        rows = {k: row for k, (row, _) in items.items()}
        values = direction._validate(rows, seen)
        return [(*item, fields) for item, fields in zip(items.values(), values, strict=True)]

    row, proposals = _item(data)
    if "target" in row:
        require(row["family"] == "transmission" and row["target"] in assembly.ROLES)
        segment(row["text"])
        fields = None
    else:
        design, _ = reference(row)
        require(design.family == "transmission")
        inspect_design(design)
        fields = dict(design.items)
    require(row["text"] not in seen)
    seen.add(row["text"])
    return [(row, proposals, fields)]


def _observe(arm, text, proposals):
    try:
        if arm == "0.31":
            view = partial.review(text)
        elif arm == "rules":
            view = component_proposals.enumerate_review(text)
        else:
            channels = MODELS if arm == "0.32" else (arm,)
            view = component_proposals.review(text, {k: proposals[k] for k in channels})
        return view, *_checked(view)
    except FAIL + (RuntimeError,):
        return None, None, {}


def _assess(arm, row, proposals, values):
    view, family, fields = _observe(arm, row["text"], proposals)
    proof = view is not None and "component_proof" in view
    exposed = assembly.ROLES.intersection(fields)
    held = view is not None and not exposed
    if values is None:
        return Counter(
            controls=1,
            control_suggested=int(bool(exposed)),
            control_proofs=int(proof),
            control_held=int(held),
            control_failed=int(view is None),
        )

    right = {
        k
        for k, v in values.items()
        if family == "transmission" and fields.get(k) == (v, row["refs"][k])
    }
    other = values.keys() - assembly.ROLES
    clear = (
        right == values.keys() == fields.keys()
        and not view["question"]
        and not view["unresolved_sentences"]
        and not view.get("open_fields")
        and not view.get("waiting")
    )
    return Counter(
        cases=1,
        proofs=int(proof),
        failed=int(view is None),
        held=int(held),
        roles=int(assembly.ROLES <= right),
        clear=int(clear),
        other_total=len(other),
        other_fields=len(right & other),
        other_complete=int(other <= right),
        wrong_role_fields=len(exposed - right),
        wrong_fields=len(fields.keys() - right),
        questions=int(bool(view and view["question"])),
        unresolved=int(bool(view and view["unresolved_sentences"])),
    )


def _compare(totals, stats, metrics):
    for arm, counts in stats.items():
        totals[arm].update(counts)
        if arm != "0.31":
            for key in metrics:
                change = assembly.CHANGES[bool(stats["0.31"][key]), bool(counts[key])]
                totals["paired"][arm][key][change] += 1


def score(lines):
    totals = {arm: Counter(cases=0, pairs=0, controls=0) for arm in ARMS}
    metrics = CASE_METRICS + PAIR_METRICS + CONTROL_METRICS
    totals["paired"] = {arm: {k: Counter() for k in metrics} for arm in ARMS[1:]}
    seen = set()
    for raw in lines:
        results = []
        for row, proposals, values in _panel(raw, seen):
            stats = {arm: _assess(arm, row, proposals, values) for arm in ARMS}
            _compare(totals, stats, CONTROL_METRICS if values is None else CASE_METRICS)
            results.append(stats)
        if len(results) == 2:
            a, b = results
            pairs = {
                arm: Counter(
                    pairs=1,
                    roles_both=a[arm]["roles"] * b[arm]["roles"],
                    clear_both=a[arm]["clear"] * b[arm]["clear"],
                )
                for arm in ARMS
            }
            _compare(totals, pairs, PAIR_METRICS)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid component panel. No partial score published.")
