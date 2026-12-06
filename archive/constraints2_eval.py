"""Evaluate controlled multi-source sentences with an independently dimensioned solid."""

import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import constraints2
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph, oracle


def feature(kind, i, **kw):
    fields = {k: f"f{i}_{k}" for k in ("x", "y", "diameter", *kw)}
    return dict(kind=kind, x_from="center", y_from="center", mirror="none", **fields)


def weighted(a, x, b, y, c=0):
    return dict(terms=[dict(source=a, scale=x), dict(source=b, scale=y)], offset=c)


def suffix(offset):
    if not offset:
        return ""
    return f" {'plus' if offset > 0 else 'minus'} {abs(offset):g} mm"


def cases():
    # Within each layout all six original solids coincide. Their edits differ.
    for layout, (x1, x2) in enumerate(((-48, 48), (48, -48), (-60, 36), (36, -60))):
        parent = 1 if layout % 2 == 0 else 2
        ordinal = "first" if parent == 1 else "second"
        height = f"f{parent}_height"
        center = (x1 + x2) / 2
        base = dict(
            parameters=dict(
                width=190,
                depth=100,
                thickness=10,
                f1_x=x1,
                f1_y=0,
                f1_diameter=36,
                f1_height=12,
                f2_x=x2,
                f2_y=0,
                f2_diameter=42,
                f2_height=8,
                f3_x=center,
                f3_y=25,
                f3_diameter=7,
                f4_x=4,
                f4_y=0,
                f4_diameter=6,
                f4_recess=9 if parent == 1 else 7,
            ),
            features=[
                feature("boss", 1, height=True),
                feature("boss", 2, height=True),
                feature("hole", 3),
                feature("boss_pocket", 4, recess=True) | dict(parent=parent),
            ],
            edits=[],
        )
        body = " ".join(
            [
                "Plate width 190 mm, depth 100 mm, thickness 10 mm.",
                f"Round boss, single, center X {x1} mm, center Y 0 mm, diameter 36 mm, height 12 mm.",
                f"Round boss, single, center X {x2} mm, center Y 0 mm, diameter 42 mm, height 8 mm.",
                f"Through hole, single, center X {center:g} mm, center Y 25 mm, diameter 7 mm.",
                f"Blind pocket on the {ordinal} feature, local X 4 mm, local Y 0 mm, diameter 6 mm, recess depth {base['parameters']['f4_recess']} mm.",
            ]
        )
        positions = [
            ("midpoint", "the midpoint between feature 1 x and feature 2 x", 0.5, 0.5, 0),
            (
                "weighted",
                "0.25 times feature 1 x plus 0.75 times feature 2 x",
                0.25,
                0.75,
                (x1 - x2) / 4,
            ),
            ("sum", "the sum of feature 1 x and feature 2 x", 1, 1, -center),
        ]
        diameters = [
            (
                "weighted",
                "half of feature 1 height plus 1/4 times feature 2 height minus 1 mm",
                0.5,
                0.25,
                -1,
            ),
            (
                "difference",
                "the difference between feature 1 height and feature 2 height plus 3 mm",
                1,
                -1,
                3,
            ),
        ]
        for pos, xtext, xs, ys, offset in positions:
            for dia, dtext, ds, es, extra in diameters:
                commands = [
                    f"Set feature 3 x to {xtext}{suffix(offset)}",
                    f"Set feature 3 diameter to {dtext}",
                    "Set feature 4 diameter to feature 3 diameter minus half of plate thickness plus 4 mm",
                    "Set feature 4 recess to the average of parent height and plate thickness minus 2 mm",
                ]
                r = deepcopy(base)
                r["relations"] = dict(
                    f3_x=weighted("f1_x", xs, "f2_x", ys, offset),
                    f3_diameter=weighted("f1_height", ds, "f2_height", es, extra),
                    f4_diameter=weighted("f3_diameter", 1, "thickness", -0.5, 4),
                    f4_recess=weighted(height, 0.5, "thickness", 0.5, -2),
                )
                for key in r["relations"]:
                    del r["parameters"][key]
                r["edits"] = [
                    dict(f1_x=x1 + 8),
                    dict(f2_x=x2 - 6),
                    dict(f1_height=14),
                    dict(f2_height=9),
                    dict(thickness=12),
                ]
                yield dict(
                    id=f"linear-{layout}-{pos}-{dia}",
                    group=pos + "_" + dia,
                    layout=layout,
                    body=body,
                    commands=commands,
                    prompt=body + " " + ". ".join(commands) + ".",
                    base=deepcopy(base),
                    target=r,
                )


def reference(case, edit):
    """Expand all four dependent fields with hand-written arithmetic outside the compiler."""
    p = case["base"]["parameters"].copy()
    x, y = p["f1_x"], p["f2_x"]
    p.update(edit)
    dx, dy = p["f1_x"] - x, p["f2_x"] - y
    pos, dia = case["group"].split("_")
    p["f3_x"] += (dict(midpoint=(dx + dy) / 2, weighted=(dx + 3 * dy) / 4, sum=dx + dy))[pos]
    h, k = p["f1_height"], p["f2_height"]
    d = (2 * h + k) / 4 - 1 if dia == "weighted" else h - k + 3
    p["f3_diameter"] = d
    p["f4_diameter"] = d + 4 - p["thickness"] / 2
    parent = case["base"]["features"][3]["parent"]
    p["f4_recess"] = ((h if parent == 1 else k) + p["thickness"] - 4) / 2
    return oracle(dict(parameters=p, features=case["base"]["features"]), {})


def assess(case):
    a = dict(request=deepcopy(case["base"]), questions=[])
    links = []
    for text in case["commands"]:
        link = constraints2.parse(text)
        require(link, "Expected a multi-source sentence.")
        constraints2.apply(a, link)
        links.append(link)
    expected = case["target"]
    r = a["request"] | dict(edits=expected["edits"])
    exact = r == expected
    graph = compile_graph(r)
    checks = []
    for e in [{}, *r["edits"]]:
        match = compare_shapes(reference(case, e), build(graph, e or None)[0])
        checks.append(
            dict(edit=e, ok=match["ok"], relative_difference=match["relative_difference"])
        )
    return case | dict(
        links=links, exact=exact, checks=checks, correct=exact and all(c["ok"] for c in checks)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(assess, cases()))
    summary = dict(
        n=len(rows),
        passed=sum(r["correct"] for r in rows),
        states=sum(len(r["checks"]) for r in rows),
        matched=sum(c["ok"] for r in rows for c in r["checks"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2) + "\n")
    print(summary)
