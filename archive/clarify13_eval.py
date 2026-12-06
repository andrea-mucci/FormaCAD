"""Replay prior omissions with reference answers, and verify new editable patterns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from . import draft13, wording7, wording8, wording13, unified_geometry as geometry
from .design import build, compare_shapes
from .hybrid_native import require


def omissions():
    file = wording13.b.ROOT / "results/gen12/wording.json"
    require(wording13.b.digest(file) == wording13.PIN, "Changed language baseline.")
    rows = json.loads(file.read_text())["rows"]
    pairs = {"long_missing": "long_labelled", "new12_missing": "new12_labelled"}
    for r in rows:
        if r["suite"] not in pairs:
            continue
        q = next(
            x["request"]
            for x in rows
            if x["suite"] == pairs[r["suite"]] and x["layout"] == r["layout"]
        )
        yield r["text"], q


def recover(pair, *, numeric_only=False):
    text, q = pair
    state = draft13.rebuild(text)
    require(len(state["missing"]) == 1, "Expected one question.")
    key = state["missing"][0]
    if key in q["parameters"]:
        answer = str(q["parameters"][key]) + " mm"
    else:
        relation = q["relations"][key]
        answer = relation["source"].split("_")[0][1:]
    try:
        draft13.turn(state, "unsure")
    except ValueError:
        pass
    else:
        raise ValueError("Accepted an ambiguous answer.")
    followup = None
    if numeric_only:
        result = draft13.rebuild(text, [answer])["request"]
    else:
        try:
            result = draft13.turn(state, answer)["request"]
        except draft13.AmbiguousNumber as question:
            resolved = (
                "same as feature " if q["relations"][key]["scale"] == 1 else "opposite of feature "
            ) + answer
            followup = dict(question=str(question), answer=resolved)
            result = draft13.turn(state, resolved)["request"]
    edit = wording8.edits(q)
    graph = geometry.compile_graph(result)
    matches = [
        compare_shapes(geometry.oracle(q, e), build(graph, e or None)[0])["ok"] for e in ({}, edit)
    ]
    return dict(
        text=text,
        question=state["question"],
        answer=answer,
        **({"followup": followup} if followup else {}),
        exact=result == q,
        edit=edit,
        nominal=matches[0],
        edited=matches[1],
        passed=result == q and all(matches),
    )


SHAPES = [
    ("counterbore diameter 5 mouth 10 depth 3", "counterbore", [5, 10, 3]),
    ("countersunk hole diameter 5 mouth 11", "countersink", [5, 11]),
    ("bored boss diameter 16 height 5 bore 6", "bored_boss", [16, 5, 6]),
    ("recessed boss diameter 18 height 6 bore 8 depth 4", "recessed_boss", [18, 6, 8, 4]),
    ("horizontal slot length 18 width 6", "slot_x", [18, 6]),
    ("vertical slot length 17 width 5", "slot_y", [17, 5]),
]


def pattern(task):
    (phrase, kind, sizes), grid = task
    text = f"Plate 118 x 68 x 9 mm. Place a {phrase} at (-36, -15) repeat 3 along X pitch ?"
    if grid:
        text += " repeat 2 along Y pitch 30"
    state = draft13.rebuild(text)
    q = draft13.turn(state, "3.6 cm")["request"]
    graph = geometry.compile_graph(q)
    checks = []
    for pitch, delta in [(36, 0), (33, 1)]:
        field = "f1_" + geometry.GEOMETRY_SIZES[kind][0]
        edit = dict(f1_pitch_x=pitch) | {field: sizes[0] + delta} if delta else {}
        # Independent, flat reference, with no pattern or link compiler.
        flat = wording7.reference(
            [
                (kind, -36 + i * pitch, y, sizes[0] + delta, *sizes[1:])
                for y in ([-15, 15] if grid else [-15])
                for i in range(3)
            ]
        )
        check = compare_shapes(geometry.oracle(flat, {}), build(graph, edit or None)[0])
        checks.append(dict(edit=edit, ok=check["ok"]))
    return dict(
        text=text,
        question=state["question"],
        answer="3.6 cm",
        checks=checks,
        passed=all(c["ok"] for c in checks),
    )


def run(jobs, numeric_only=False):
    from functools import partial

    with ProcessPoolExecutor(jobs, initializer=wording13.b.worker) as pool:
        prior = list(pool.map(partial(recover, numeric_only=numeric_only), omissions()))
        new = list(pool.map(pattern, [(shape, grid) for shape in SHAPES for grid in (False, True)]))
    return {
        k: dict(n=len(rows), passed=sum(r["passed"] for r in rows), rows=rows)
        for k, rows in [("prior", prior), ("patterns", new)]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--numeric-only",
        action="store_true",
        help="Replay the original ambiguous number-only reference replies",
    )
    args = p.parse_args()
    print(json.dumps(run(args.jobs, args.numeric_only), indent=2, allow_nan=False))
