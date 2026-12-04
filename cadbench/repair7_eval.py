"""Deterministic, synthetic development checks for bounded plate repair."""

from copy import deepcopy
import json
from pathlib import Path

from .repair7 import suggest, suggest_stress


def _feature(kind, x=0, y=0, **sizes):
    return dict(kind=kind, x=x, y=y, x_from="center", y_from="center", mirror="none", **sizes)


def cases():
    # Expected changes come from the drawing dimensions, independent of the search.
    for i in range(4):
        p = dict(width=60 + 2 * i, depth=40 + 2 * i, thickness=8)
        edit = [dict(thickness=9)]

        def part(features, **params):
            return dict(parameters=p | params, features=features, edits=edit)

        hole = _feature("hole", "x", diameter="dia")
        r = part([hole, _feature("hole", "-x", diameter="large")], x=5 + i, dia=10 + i)
        r["relations"] = dict(large=dict(source="dia", scale=2, offset=0))
        yield "linked_holes", i, r, dict(dia=[10, 9, 8, 7, 6, 5]), dict(dia=[6, 7, 9, 10][i])

        boss = _feature("boss", diameter="outer", height="rise")
        child = _feature("boss_hole", "x", diameter="dia", parent=1)
        r = part([boss, child], outer=15 + 2 * i, rise=5, x=4 + i, dia=6)
        # Nominally feasible. The requested 8 mm bore edit breaches the boss wall.
        r["edits"] = [dict(dia=8)]
        yield (
            "attached_edit",
            i,
            r,
            dict(outer=[16 + 2 * i, 17 + 2 * i, 18 + 2 * i]),
            dict(outer=17 + 2 * i),
        )

        tilt = _feature("tilted_y", "x", angle="angle", diameter="dia")
        r = part([tilt], x=-26 - i, angle=20, dia=6)
        yield "inclined_exit", i, r, dict(x=[-25 - i, -24 - i, -23 - i, -22 - i]), dict(x=-23 - i)

        r = part([hole], x=25 + i, dia=6, finish_size=4)
        r["finish"] = dict(kind="chamfer", edges="top", size="finish_size")
        yield "rim", i, r, dict(finish_size=dict(min=1, max=3, step=0.5)), dict(finish_size=1.5)

        rect = _feature("rectangle", "x", "y", length="span", width="span")
        r = part([rect, _feature("hole", diameter="dia")], x=27 + i, y=17 + i, span=8, dia=8)
        yield (
            "two_edges",
            i,
            r,
            dict(x=[26 + i, 25 + i, 24 + i], y=[16 + i, 15 + i, 14 + i]),
            dict(x=25 + i, y=15 + i),
        )

        seat = _feature("counterbore", diameter="dia", mouth="mouth", recess="recess")
        r = part([seat], dia=8 + i, mouth=7 + i, recess=9)
        yield (
            "seat_floor_and_mouth",
            i,
            r,
            dict(mouth=[8 + i, 9 + i, 10 + i], recess=[8, 7, 6]),
            dict(mouth=9 + i, recess=7),
        )

        yield "locked_floor", i, r, dict(mouth=[8 + i, 9 + i, 10 + i]), None
        yield "already_valid", i, part([hole], x=12 + i, dia=6), dict(x=[11, 10]), {}


def stress():
    """Replay the archived learned choice, without passing outcome labels to search."""
    root = Path(__file__).resolve().parents[1] / "results/gen6"
    scores = json.loads((root / "feedback6.json").read_text())["rows"]
    rows = []
    for line in (root / "feedback6-data.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["split"] != "grid_test":
            continue
        i = item["index"]
        choice = scores[i]["methods"]["learned"]
        edit = item["trials"][choice["trial"]]["edit"]
        ((key, value),) = edit.items()
        # Keep the historical nominal design out of the search space.
        nominal = item["request"]["parameters"][key]
        options = [round(value * f / 100, 8) for f in (85, 90, 95, 105, 110, 115)]
        allowed = {key: [x for x in options if abs(x - nominal) > 1e-7]}
        result = suggest_stress(dict(request=item["request"], feedback=dict(tested=edit)), allowed)
        rows.append(
            dict(
                index=i,
                previous_failure=choice["failed"],
                tested=edit,
                allowed=allowed,
                status=result["status"],
                delta=result.get("delta"),
                attempts=result["attempts"],
            )
        )
    return dict(
        cases=len(rows),
        previous_failures=sum(r["previous_failure"] for r in rows),
        suggested=sum(r["status"] == "suggested" and r["previous_failure"] for r in rows),
        unresolved=sum(r["status"] == "unresolved" for r in rows),
        valid=sum(r["status"] == "valid" for r in rows),
        rows=rows,
    )


def evaluate():
    rows = []
    for family, index, request, allowed, target in cases():
        saved = deepcopy(request)
        result = suggest(request, allowed)
        attempts = result["attempts"]
        delta = result.get("delta", {} if result["status"] == "valid" else None)
        if request != saved or delta != target:
            raise AssertionError((family, index, target, result))
        if delta:
            expected = deepcopy(request)
            expected["parameters"].update(target)
            if result["suggestion"] != expected or len(attempts[-1]["checked"]) != 1 + len(
                request["edits"]
            ):
                raise AssertionError((family, index, "intent or edit verification"))
        # One-driver trials are a prefix of the common ranked search, sharing verification.
        rows.append(
            dict(
                family=family,
                index=index,
                request=request,
                allowed=allowed,
                expected=target,
                status=result["status"],
                attempts=len(attempts),
                initial_failure=attempts[0].get("reason"),
                delta=delta,
                verified=attempts[-1]["checked"] if delta is not None else [],
            )
        )
    positive = [r for r in rows if r["expected"]]
    return dict(
        source="synthetic development cases",
        gen6_stress=stress(),
        cases=len(rows),
        repairable=len(positive),
        nearest_single=sum(r["attempts"] == 2 for r in positive),
        exhaustive_single=sum(len(r["delta"]) == 1 for r in positive),
        bounded_grid=sum(r["status"] == "suggested" for r in positive),
        valid_unchanged=sum(r["status"] == "valid" for r in rows),
        unresolved=sum(r["status"] == "unresolved" for r in rows),
        verified_repaired_states=sum(len(r["verified"]) for r in positive),
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
