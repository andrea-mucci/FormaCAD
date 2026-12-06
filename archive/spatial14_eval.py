"""Test held-out clause orders, novel labels and invalid controls against spatial references."""

import json
import hashlib
from . import spatial14 as s, spatial14_train as train, spatial13
from .design import compare_shapes

DEMO = [
    "Upper rise 9 mm, 18 mm cap diameter, base diameter 42 mm, first rise 1.4 cm, waist diameter 32 mm",
    "Horizontal offset 5 mm, 0.4 cm rod diameter, vertical travel 30 mm",
]
FREE = [
    (
        "The bottom diameter is 42 mm, use 32 mm at the middle diameter, 18 mm at the top diameter, make the lower rise 14 mm, the upper rise 9 mm",
        0,
    ),
    ("Start at 42 mm across, narrow to 32 mm, finish at 18 mm, climb 14 mm, then another 9 mm", 0),
    ("Give me 30 mm of vertical travel, a circle diameter of 4 mm, and a lateral bend of 5 mm", 1),
    ("I want a solid round strand 4 mm thick, lift it 30 mm, drift 5 mm right", 1),
]


def cases():
    for k in range(2):
        for i, order in enumerate(train.orders(k, True)):
            p = dict(
                zip(
                    s.FIELDS[k],
                    ([42 + i / 10, 32, 18, 14, 9] if not k else [4, 30 + i, 5]),
                    strict=True,
                )
            )
            parts = []
            for j, key in enumerate(order):
                label = s.LABELS[key][(i + j) % 4]
                parts.append(
                    f"please use {p[key]} mm for the {label}"
                    if j % 2
                    else f"{label} should be {p[key]} mm"
                )
            yield "held_order", ", ".join(parts), p
    for text, k in FREE:
        yield "free", text, spatial13.parse((spatial13.LOFT, spatial13.SWEEP)[k])
    for text in [
        DEMO[0].replace("base diameter", "base top diameter"),
        DEMO[1].replace("rod diameter", "vertical rod diameter"),
        DEMO[0].replace("first rise", "upper rise"),
        DEMO[1].replace("5 mm", "50 mm"),
        DEMO[1].replace("mm", ""),
        DEMO[0] + ", drill a hole",
        DEMO[1].replace("offset", "offset along y"),
        DEMO[0].replace("18 mm", "-18 mm"),
        DEMO[1].replace("rod diameter", "rod radius"),
        DEMO[0].replace("32 mm", "32 or 34 mm"),
    ]:
        yield "control", text, None


def lookup(text, target):
    """Exact label vocabulary baseline. Count correct bindings before geometry."""
    table = {frozenset(s.words(label)): key for key, labels in s.LABELS.items() for label in labels}
    try:
        rows = s.clauses(text)
        p = {table[frozenset(row["tokens"]) - set(s.KINDS)]: row["mm"] for row in rows}
        kind = "loft" if len(rows) == 5 else "sweep"
        q = spatial13.parse(s.canonical(kind, p))
    except (ValueError, KeyError):
        return target is None
    return q == target


def score(text, target):
    try:
        a = s.predict(text)
    except ValueError as exc:
        return dict(passed=target is None, outcome="refused", reason=str(exc))
    p = a["parameters"]
    if p != target:
        return dict(passed=False, outcome="wrong", predicted=p)
    # Independent graph extraction from generated restricted source.
    import ast
    from . import sections, sweeps
    from .design import build

    module = sections if "base" in p else sweeps
    graph = module.extract(ast.parse(spatial13.source(p)))
    checks = []
    for edit in ({}, {k: v * 1.05 for k, v in target.items()}):
        match = compare_shapes(spatial13.reference(target | edit), build(graph, edit or None)[0])
        checks.append(match["ok"])
    return dict(
        passed=all(checks),
        outcome="verified" if all(checks) else "geometry_failure",
        predicted=p,
        checks=checks,
    )


def run():
    rows = []
    for suite, text, q in cases():
        rows.append(
            dict(suite=suite, text=text, target=q, lookup=lookup(text, q), **score(text, q))
        )
    totals = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == suite]
        totals[suite] = dict(
            n=len(group),
            lookup=sum(r["lookup"] for r in group),
            passed=sum(r["passed"] for r in group),
            wrong=sum(r["outcome"] == "wrong" for r in group),
        )
    return dict(
        weights=hashlib.sha256(s.WEIGHTS.read_bytes()).hexdigest(), totals=totals, rows=rows
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
