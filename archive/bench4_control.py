"""Inject candidate pairs to isolate geometry selection from language prediction."""

import argparse
from copy import deepcopy
from pathlib import Path
from . import bench3, bench4_cases, blind3, search4
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph


def pair(source, r):
    r = deepcopy(r)
    r["edits"] = []
    return dict(
        source=source,
        request=r,
        bindings=[dict(parameter=k) for k in blind3.names(r)],
        questions=[],
        warnings=[],
    )


def wide(anchor, x, x2):
    r = bench4_cases.target("x", x, 0, anchor)
    r["parameters"].update(f2_x=x2, f2_y=0, f2_diameter=8)
    r["features"].append(
        r["features"][0] | dict(x_from="center", x="f2_x", y="f2_y", diameter="f2_diameter")
    )
    return r


def cases():
    yield (
        "invalid nominal",
        pair("outside", bench4_cases.target("x", 95, 10, "center")),
        pair("inside", bench4_cases.target("x", 29, 10, "center")),
    )
    yield (
        "fragile edit",
        pair("edge", wide("left", 15, -64.5)),
        pair("center", wide("center", -56, -64.5)),
    )
    yield (
        "same nominal",
        pair("edge", wide("left", 15, -25)),
        pair("center", wide("center", -56, -25)),
    )
    yield (
        "different nominal",
        pair("left", bench4_cases.target("x", 23, 12, "left")),
        pair("right", bench4_cases.target("x", 23, 12, "right")),
    )


def equivalent(a, b, edit=None):
    shapes = [build(compile_graph(x["request"]), edit)[0] for x in (a, b)]
    result = compare_shapes(*shapes)
    require(result["status"] in ("pass", "fail"), "Inconclusive comparison")
    return result["ok"]


def run():
    rows = []
    for group, a, b in cases():
        same = None if group == "invalid nominal" else equivalent(a, b)
        require(
            same
            == {
                "invalid nominal": None,
                "fragile edit": True,
                "same nominal": True,
                "different nominal": False,
            }[group],
            "Unexpected nominal geometry",
        )
        if group == "same nominal":
            require(not equivalent(a, b, dict(width=145)), "Expected distinct edited solids")
        for options in ([a, b], [b, a]):
            result = search4.select(deepcopy(options), 2, [], "Controlled candidate injection")
            chosen = result["selection"]["source"]
            question = result.get("clarification")
            require(
                chosen
                == {"invalid nominal": "inside", "fragile edit": "center"}.get(
                    group, options[0]["source"]
                ),
                "Unexpected selected interpretation",
            )
            require(bool(question) == (group != "invalid nominal"), "Unexpected clarification")
            rows.append(
                dict(
                    group=group,
                    order=[x["source"] for x in options],
                    same_nominal=same,
                    selection=result["selection"],
                    clarification=question,
                    candidates=[
                        {k: x[k] for k in ("source", "geometry", "initial_rank")}
                        for x in result["candidates"]
                    ],
                )
            )
    return dict(injected=True, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    bench3.dump(p.parse_args().output, run())
