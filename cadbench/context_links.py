"""Separate end-to-end probes for explicit dimension sharing and learned attachments."""

import argparse
import json
from pathlib import Path

from .design import build, compare_shapes
from .unified_geometry import compile_graph, oracle


def cases():
    # Independent reference graphs. Every edit starts at nominal. Changing the
    # selected height crosses the other boss without moving the attachment.
    for index, selector in enumerate(
        (
            "tallest",
            "shortest",
            "widest",
            "narrowest",
            "leftmost",
            "rightmost",
            "earliest",
            "latest",
        )
    ):
        for reverse in (False, True):
            left = (-48, 36, 12)
            right = (48, 44, 8)
            a, b = (right, left) if reverse else (left, right)
            which = (0, 1, 1, 0, 0, 1)[index] ^ reverse if index < 6 else index - 6
            parent = (1, 3)[which]
            h = (a, b)[which][2]

            def boss(v):
                x, d, z = v
                return f"Round boss, single, center X {x} mm, center Y 0 mm, diameter {d} mm, height {z} mm."

            prompt = " ".join(
                [
                    "Plate width 180 mm, depth 100 mm, thickness 10 mm.",
                    boss(a),
                    "Through hole, single, center X 0 mm, center Y 25 mm, diameter 6 mm.",
                    boss(b),
                    f"Blind pocket on the {selector} boss, local X 4 mm, local Y 0 mm, diameter 6 mm, recess depth {h} mm.",
                    "Link feature 4 diameter to feature 2 diameter.",
                    "Link feature 4 recess to parent height.",
                ]
            )
            p = dict(width=180, depth=100, thickness=10)
            features = []

            def add(kind, **fields):
                f = dict(kind=kind, x_from="center", y_from="center", mirror="none")
                for k, v in fields.items():
                    if isinstance(v, str):
                        f[k] = v
                    else:
                        key = f"f{len(features) + 1}_{k}"
                        p[key] = v
                        f[k] = key
                features.append(f)

            add("boss", x=a[0], y=0, diameter=a[1], height=a[2])
            add("hole", x=0, y=25, diameter=6)
            add("boss", x=b[0], y=0, diameter=b[1], height=b[2])
            add("boss_pocket", x=4, y=0, diameter="f2_diameter", recess=f"f{parent}_height")
            features[-1]["parent"] = parent
            edits = [
                dict(f2_diameter=9),
                {f"f{parent}_height": 16 if h == 8 else 6},
                {f"f{parent}_x": (-36 if p[f"f{parent}_x"] < 0 else 36)},
            ]
            yield dict(
                id=selector + ("-reverse" if reverse else ""),
                prompt=prompt,
                target=dict(parameters=p, features=features, edits=edits),
            )


def assess(parser, case):
    r = case["target"]
    compile_graph(r)
    expected = [oracle(r, e) for e in [{}, *r["edits"]]]
    try:
        a = parser.inspect(case["prompt"])
        actual = a["request"]
        equal = actual == (r | dict(edits=[]))
        graph = compile_graph(actual | dict(edits=r["edits"]))
        checks = [
            compare_shapes(shape, build(graph, e or None)[0])["ok"]
            for shape, e in zip(expected, [{}, *r["edits"]], strict=True)
        ]
        return dict(
            case,
            correct=equal and all(checks),
            exact_links_and_fields=equal,
            states=checks,
            prediction=actual,
        )
    except ValueError as exc:
        return dict(case, correct=False, error=str(exc))


if __name__ == "__main__":
    from . import context

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    parser = context.load()
    rows = [assess(parser, c) for c in cases()]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(sum(r["correct"] for r in rows), "/", len(rows))
