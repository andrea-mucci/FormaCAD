"""Scripted dialogue fixtures with explicit graph targets and independent edit probes."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from . import affine, dialog10, example9, unified_geometry as geometry
from .design import build, compare_shapes
from .hybrid_native import require
from .wording7 import reference


def link(source, scale=1, offset=0):
    return dict(source=source, scale=scale, offset=offset)


def pair(a, b, offset=0, scales=(0.5, 0.5)):
    return dict(
        terms=[dict(source=a, scale=scales[0]), dict(source=b, scale=scales[1])], offset=offset
    )


def scripts():
    part = example9.target()
    twin = reference([("hole", -33, 3, 8), ("hole", 31, -4, 10), ("boss", 0, 3, 12, 6)])
    # A change specifies the exact field and its new constant or relation.
    # A list specifies the required clarification options. Other strings are
    # expected non-edit outcomes. These targets never use the language parser.
    yield (
        "chained",
        part,
        [
            (
                "Set the boss diameter to twice the hole diameter plus 1 mm",
                ("f3_diameter", link("f1_diameter", 2, 1)),
            ),
            (
                "Link the window x to halfway between the hole x and the boss x plus 2 mm",
                ("f2_x", pair("f1_x", "f3_x", 2)),
            ),
            (
                "Link the boss y to opposite of the window y plus 2 mm",
                ("f3_y", link("f2_y", -1, 2)),
            ),
            ("Set the hole y to -1/2 inch", ("f1_y", -12.7)),
            ("Increase it by 1 mm", ("f1_y", -11.7)),
            ("Set its diameter to 1 cm", ("f1_diameter", 10)),
        ],
        [dict(f1_y=8), dict(f1_x=-42, f3_x=44), dict(f1_diameter=14)],
    )
    yield (
        "same_nominal_new_driver",
        part,
        [
            ("Tie the window width to the hole diameter", ("f2_width", link("f1_diameter"))),
            ("Tie the boss diameter to the window width", ("f3_diameter", link("f2_width"))),
            ("Unlink the window width", ("f2_width", 12)),
            ("Increase it by 2 mm", ("f2_width", 14)),
            ("Undo", "undone"),
        ],
        [dict(f1_diameter=16), dict(f2_width=15)],
    )
    yield (
        "two_questions",
        twin,
        [
            (
                "Link the hole diameter to half the diameter plus 1 mm",
                ["f1_diameter", "f2_diameter"],
            ),
            ("The second hole", ["f1_diameter", "f2_diameter", "f3_diameter"]),
            ("The boss", ("f2_diameter", link("f3_diameter", 0.5, 1))),
            ("Change the boss diameter to 16", ("f3_diameter", 16)),
            ("Increase its height by 0.1 cm", ("f3_height", 7)),
        ],
        [dict(f3_diameter=20)],
    )
    yield (
        "cancel_and_recover",
        twin,
        [
            ("Set the hole X to 34", ["f1_x", "f2_x"]),
            ("yes", "refused"),
            ("cancel", "cancelled"),
            ("change the second hole x to 34 mm", ("f2_x", 34)),
            ("decrease that by 1 cm", ("f2_x", 24)),
            ("undo", "undone"),
            ("raise it by 2 mm", ("f2_x", 36)),
        ],
        [dict(f2_x=30)],
    )
    yield (
        "reject_invalid",
        part,
        [
            ("Set the window length to 70 cm", "refused"),
            ("Link hole y to boss y", "refused"),
            ("Set boss diameter to 14 mm", "refused"),
            ("Link plate width to window width", "refused"),
            ("Link window x to 0 times hole x", "refused"),
            ("Set hole diameter to 8 and boss height to 5", "refused"),
            ("Set the diameter to 12 mm", ["f1_diameter", "f3_diameter"]),
            ("hole diameter", ("f1_diameter", 12)),
            ("Set it to -5", "refused"),
            ("Increase it by 2", ("f1_diameter", 14)),
        ],
        [dict(f1_diameter=10)],
    )
    yield (
        "weighted",
        twin,
        [
            (
                "Set the boss x to 1/4 times first hole x plus 0.75 * second hole x minus 0.5 cm",
                ("f3_x", pair("f1_x", "f2_x", -5, (0.25, 0.75))),
            ),
            (
                "Set boss y to half of first hole y minus half of second hole y",
                ("f3_y", pair("f1_y", "f2_y", 0, (0.5, -0.5))),
            ),
            (
                "Make the boss height = half the plate thickness",
                ("f3_height", link("thickness", 0.5)),
            ),
            ("Set plate thickness to 1/2 in", ("thickness", 12.7)),
        ],
        [dict(f1_x=-35, f2_y=6, thickness=12)],
    )
    # A valid nominal edit can still invalidate a previously saved variation.
    yield (
        "preserve_variants",
        part | dict(edits=[dict(f1_y=25)]),
        [
            ("Set plate depth to 52 mm", "refused"),
            ("Link hole y to plate depth", "refused"),
            ("Set plate depth to 82 mm", ("depth", 82)),
        ],
        [dict(f1_y=25)],
    )


def expected_change(request, key, value):
    result = deepcopy(request)
    if isinstance(value, dict):
        result["parameters"].pop(key, None)
        result.setdefault("relations", {})[key] = value
    else:
        result.get("relations", {}).pop(key, None)
        result["parameters"][key] = value
    if not result.get("relations"):
        result.pop("relations", None)
    return result


def run(name, initial, script, probes):
    state = dialog10.start(initial)
    expected = initial
    undo = []
    rows = []
    for text, target in script:
        status = target
        if isinstance(target, tuple):
            status = "applied"
            undo.append(expected)
            expected = expected_change(expected, *target)
        elif isinstance(target, list):
            status = "ask"
        elif target == "undone":
            expected = undo.pop()
        state = dialog10.turn(state, text)
        correct = state["status"] == status and state["request"] == expected
        if status == "ask":
            correct = correct and state["pending"]["choices"] == target
        rows.append(state["history"][-1] | dict(expected=target, correct=correct))
    request = dialog10.reviewed(state)
    graph = geometry.compile_graph(request)
    checks = []
    for edit in [{}, *probes]:
        # Flatten the independently specified expected relationships before
        # constructing a reference shape, so the geometry path sees constants.
        flat = expected | dict(parameters=affine.expand_parameters(expected, edit), edits=[])
        flat.pop("relations", None)
        ok = compare_shapes(build(graph, edit or None)[0], geometry.oracle(flat, {}))["ok"]
        checks.append(dict(edit=edit, ok=ok))
    return dict(
        name=name,
        initial=initial,
        turns=rows,
        final=request,
        checks=checks,
        passed=all(r["correct"] for r in rows) and all(r["ok"] for r in checks),
    )


def paraphrases():
    """Several ways of requesting each of three edits after the same accepted turn."""
    state = dialog10.turn(dialog10.start(example9.target()), "Set the hole Y to -8 mm")
    require(state["status"] == "applied", "Missing dialogue context")
    groups = [
        (
            ("f1_y", -10),
            [
                "Actually, make it -1 cm.",
                "Decrease that by 2 mm",
                "Move it down two millimetres",
                "I meant minus ten on Y",
            ],
        ),
        (
            ("f1_diameter", 10),
            [
                "Set its diameter to 10 mm",
                "Change the diameter of the hole to 1 cm",
                "Make the hole 10 mm across",
                "Can we bring its diameter down to ten?",
            ],
        ),
        (
            ("f3_y", link("f2_y", -1)),
            [
                "Tie the boss Y to opposite of the window Y",
                "Set f3_y to -1 * f2_y",
                "Keep the boss as far from the centerline as the window, on the other side",
                "From now on mirror the window's Y for the boss",
            ],
        ),
    ]
    rows = []
    for target, texts in groups:
        expected = expected_change(state["request"], *target)
        for text in texts:
            result = dialog10.turn(state, text)
            applied = result["status"] == "applied"
            rows.append(
                dict(
                    text=text,
                    target=target,
                    status=result["status"],
                    exact=applied and result["request"] == expected,
                )
            )
    return dict(
        context=state["history"][0]["text"],
        n=len(rows),
        exact=sum(r["exact"] for r in rows),
        wrong_applied=sum(r["status"] == "applied" and not r["exact"] for r in rows),
        rows=rows,
    )


def benchmark():
    sessions = [run(*case) for case in scripts()]
    rows = [row for s in sessions for row in s["turns"]]
    solids = [row for s in sessions for row in s["checks"]]
    return dict(
        scope="AI-authored development scripts, reviewed starts, deterministic follow-ups",
        paraphrases=paraphrases(),
        sessions=len(sessions),
        passed=sum(s["passed"] for s in sessions),
        turns=len(rows),
        correct=sum(r["correct"] for r in rows),
        outcomes=dict(Counter(r["status"] for r in rows)),
        solids=len(solids),
        matching=sum(r["ok"] for r in solids),
        rows=sessions,
    )


def demo(out):
    _, initial, script, probes = next(scripts())
    state = dialog10.start(initial)
    for text, _ in script:
        state = dialog10.turn(state, text)
        require(state["status"] == "applied", "The demo instruction failed.")
    out.mkdir(parents=True, exist_ok=False)
    (out / "initial.json").write_text(json.dumps(initial, indent=2, sort_keys=True) + "\n")
    (out / "session.json").write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    request = dialog10.reviewed(dialog10.load(out / "session.json"))
    require(
        geometry.export(request | dict(edits=probes), out / "native")["ok"], "Native export failed."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", type=Path)
    args = p.parse_args()
    if args.demo:
        demo(args.demo)
    else:
        result = benchmark()
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        if result["passed"] != result["sessions"]:
            raise SystemExit(1)
