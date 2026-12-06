"""Contrast formulas that agree at nominal dimensions but respond differently to edits."""

from copy import deepcopy
import argparse
import json
from pathlib import Path
from .context_links import cases as layouts
from .design import build, compare_shapes
from .unified_geometry import compile_graph, oracle


def cases():
    # All formulas share the same nominal 6 mm pocket diameter.
    variants = [
        ("half", 12, 0.5, 0, "Make feature 4 diameter half the diameter of feature 2"),
        ("double", 3, 2, 0, "Set the diameter of feature 4 to twice the diameter of feature 2"),
        ("clearance", 8, 1, -2, "Keep feature 4 diameter 2 mm smaller than feature 2 diameter"),
        (
            "allowance",
            4,
            1,
            2,
            "Make the diameter of feature 4 equal to feature 2 diameter plus 2 mm",
        ),
        ("combined", 10, 0.5, 1, "Set feature 4 diameter to half of feature 2 diameter plus 1 mm"),
        ("chain", 6, 0.5, 3, "Make feature 4 diameter 0.5 times feature 2 diameter plus 3 mm"),
        ("minus_six", 12, 1, -6, "Set feature 4 diameter to feature 2 diameter minus 6 mm"),
        ("plus_three", 3, 1, 3, "Make feature 4 diameter 3 mm larger than feature 2 diameter"),
    ]
    for j, base in enumerate(list(layouts())[:4]):
        for label, d, s, b, command in variants:
            r = deepcopy(base["target"])
            p = r["parameters"]
            child = r["features"][-1]
            h = child["recess"]
            child.update(diameter="f4_diameter", recess="f4_recess")
            p["f2_diameter"] = d
            r["relations"] = dict(
                f4_diameter=dict(source="f2_diameter", scale=s, offset=b),
                f4_recess=dict(source=h, scale=0.5, offset=0),
            )
            body = (
                base["prompt"]
                .split(" Link ")[0]
                .replace("25 mm, diameter 6 mm", f"25 mm, diameter {d} mm")
                .replace(f"recess depth {p[h]} mm", f"recess depth {p[h] // 2} mm")
            )
            prefix = ""
            if label == "chain":
                prefix = "Set feature 2 diameter to plate thickness minus 4 mm. "
                del p["f2_diameter"]
                r["relations"]["f2_diameter"] = dict(source="thickness", scale=1, offset=-4)
                r["edits"][0] = dict(thickness=12)
            else:
                r["edits"][0] = dict(f2_diameter=d + 2)
            prompt = (
                body
                + " "
                + prefix
                + command
                + ". Make feature 4 recess half the height of its parent."
            )
            yield dict(id=f"{label}-{j}", group=label, prompt=prompt, target=r)


def reference(case, edit):
    """Build the target with explicit values, independently of formula lowering."""
    r = case["target"]
    p = r["parameters"] | edit
    if case["group"] == "chain":
        p["f2_diameter"] = p["thickness"] - 4
    d = p["f2_diameter"]
    p["f4_diameter"] = dict(
        minus_six=d - 6,
        plus_three=d + 3,
        half=d / 2,
        double=2 * d,
        clearance=d - 2,
        allowance=d + 2,
        combined=d / 2 + 1,
        chain=d / 2 + 3,
    )[case["group"]]
    p["f4_recess"] = p["f%d_height" % r["features"][-1]["parent"]] / 2
    return oracle(dict(features=r["features"], parameters=p), {})


def assess(parser, case):
    r = case["target"]
    edits = [{}, *r["edits"]]
    targets = [reference(case, e) for e in edits]
    graph = compile_graph(r)
    if not all(
        compare_shapes(t, build(graph, e or None)[0])["ok"]
        for t, e in zip(targets, edits, strict=True)
    ):
        raise ValueError("Invalid reference " + case["id"])
    try:
        a = parser.inspect(case["prompt"])
        actual = a["request"]
        exact = actual == r | dict(edits=[])
        predicted = compile_graph(actual | dict(edits=r["edits"]))
        states = [
            compare_shapes(t, build(predicted, e or None)[0])["ok"]
            for t, e in zip(targets, edits, strict=True)
        ]
        return dict(
            case,
            correct=exact and all(states),
            exact=exact,
            states=states,
            prediction=actual,
            generated=a["generated"],
        )
    except ValueError as exc:
        return dict(case, correct=False, error=str(exc))


if __name__ == "__main__":
    from . import gen

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = gen.load()
    rows = [assess(model, c) for c in cases()]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(sum(r["correct"] for r in rows), "/", len(rows))
