"""Audit two-driver fits by complete enumeration and rerun the Gen-12 diagonal cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys

from . import dialog11, repair7, repair11, repair12, repair12_data, repair13, wording7
from .hybrid_native import graph_digest, require


def cases():
    """Synthetic boundary probes. Every grid allows both drivers to move."""
    for i in range(3):
        h = 9 + i
        r = 6 + i
        # Each family includes an invalid target. Some grids have no feasible repair.
        layouts = [
            (
                "counterbore",
                [("counterbore", 0, 0, 6, 14 + i, 3)],
                "f1_diameter",
                15 + i,
                "f1_mouth",
            ),
            ("countersink", [("countersink", 0, 0, 6, 14 + i)], "f1_mouth", 5, "f1_diameter"),
            ("boss wall", [("bored_boss", 0, 0, 16 + i, 5, 6)], "f1_bore", 17 + i, "f1_diameter"),
            ("boss floor", [("recessed_boss", 0, 0, 16, 5, 6, 3)], "f1_recess", h + 6, "f1_height"),
            ("slot", [("slot_y", 0, 0, 18 + i, 8)], "f1_width", 20 + i, "f1_length"),
            ("edge", [("hole", 0, 0, 10)], "f1_x", 55, "width"),
            (
                "linked diameters",
                [("hole", -15, 0, 10), ("boss", 43, 0, "f1_diameter", 4)],
                "f1_diameter",
                34,
                "f2_x",
            ),
            ("saved thickness", [("pocket", 0, 0, 10, 3)], "f1_recess", h - 1, "thickness"),
            ("saved width", [("hole", 0, 0, 10)], "f1_x", 46, "f1_diameter"),
            (
                "round contact",
                [("hole", -25, 0, 2 * r), ("hole", 0, 2 * r - 2, 2 * r)],
                "f1_x",
                -3,
                "f1_y",
            ),
            (
                "corner contact",
                [("hole", -25, 0, 2 * r), ("rectangle", 0, 5 + r - 2, 10, 10)],
                "f1_x",
                -8,
                "f1_y",
            ),
            ("coincident", [("hole", -25, 0, 2), ("hole", 0, 0, 2)], "f1_x", 0, "f1_y"),
        ]
        for family, layout, key, target, second in layouts:
            q = wording7.reference(layout)
            q["parameters"]["thickness"] = h
            if family == "saved thickness":
                q["edits"] = [dict(thickness=h - 2)]
            if family == "saved width":
                q["edits"] = [dict(width=100)]
            yield dict(
                family=family,
                request=q,
                key=key,
                target=target,
                second=second,
                tolerance=i + 1,
                secondary_tolerance=1 if i == 0 else 2,
                step=1,
            )


def refusal(case):
    q = case["request"]
    state = dialog11.turn(dialog11.start(q), f"set parameter {case['key']} to {case['target']} mm")
    require(state["status"] == "refused" and state["request"] == q, "Expected unchanged refusal.")
    return state


def counts(report):
    attempts = report["attempts"]
    return dict(checks=len(attempts), solid_pairs=sum(len(a["checked"]) for a in attempts))


def exhaustive(c):
    """Independent integer-mm loops. Fresh compile and verification for every eligible pair."""
    q, a, b = c["request"], c["key"], c["second"]
    x, y = c["target"], q["parameters"][b]
    require(c["step"] == 1, "Enumeration fixtures use whole millimetres.")
    verified = []
    for u in range(x - c["tolerance"], x + c["tolerance"] + 1):
        if u == q["parameters"][a]:
            continue
        for v in range(y - c["secondary_tolerance"], y + c["secondary_tolerance"] + 1):
            if (u, v) == (x, y):
                continue
            trial = deepcopy(q)
            trial["parameters"].update({a: u, b: v})
            result = repair7.verify(trial)
            verified.append(((u - x) ** 2 + (v - y) ** 2, [u, v], result))
    best = min((d for d, _, r in verified if r["ok"]), default=None)
    nearest = [p for d, p, r in verified if d == best and r["ok"]]
    return dict(
        checks=len(verified),
        feasible=sum(r["ok"] for _, _, r in verified),
        solid_pairs=sum(len(r["checked"]) for _, _, r in verified),
        values=nearest,
        distance_first_checks=sum(best is None or d <= best for d, _, _ in verified),
        can_keep_target=any(p[0] == x and r["ok"] for _, p, r in verified),
    )


def pair_review(c):
    state = refusal(c)
    before = deepcopy(state)
    a, b = c["key"], c["second"]
    single = repair11.suggest(state, c["tolerance"], c["step"])
    report = repair13.suggest(state, b, c["tolerance"], c["secondary_tolerance"], c["step"])
    full = exhaustive(c)
    require(state == before, "Search altered the conversation.")
    values = [[v["values_mm"][a], v["values_mm"][b]] for v in report["choices"]]
    require(
        values == full["values"] and report["grid_points"] == full["checks"],
        "Enumeration mismatch.",
    )
    require(
        len(report["attempts"]) + report["screened"] == full["distance_first_checks"],
        "Incomplete shell.",
    )
    require(
        report["nearest_certified"] == bool(values) and not report["inconclusive"],
        "Uncertain result.",
    )
    for i in range(1, len(values) + 1):
        accepted = repair13.apply(state, report, i)
        restored = dialog11.turn(accepted, "undo")
        require(all(restored[k] == state[k] for k in ("request", "focus", "undo")), "Undo failed.")
    return dict(
        case=c,
        exhaustive=full,
        single=dict(values=[v["value_mm"] for v in single["choices"]], **counts(single)),
        pair=dict(
            values=values,
            screened=report["screened"],
            reasons=report["rejections"],
            certified=report["nearest_certified"],
            accepted_and_undone=len(values),
            **counts(report),
        ),
    )


def diagonal_review(c):
    state = refusal(c)
    args = (c["tolerance"], c["step"])
    single = repair11.suggest(state, *args)
    learned = repair12.suggest(state, *args)
    pair = repair13.suggest(state, "f1_y", args[0], 0, args[1])

    def record(report):
        return dict(values=[v["value_mm"] for v in report["choices"]], **counts(report))

    values = [v["values_mm"]["f1_x"] for v in pair["choices"]]
    require(
        values == record(single)["values"] and pair["nearest_certified"],
        "Diagonal nearest mismatch.",
    )
    return dict(
        case=c,
        single=record(single),
        learned=record(learned),
        pair=dict(
            values=values,
            screened=pair["screened"],
            certified=pair["nearest_certified"],
            **counts(pair),
        ),
    )


def summary(rows, reference):
    totals = dict(n=len(rows))
    for method in ("single", "learned", "pair", "exhaustive"):
        if method not in rows[0]:
            continue
        scores = [r[method] for r in rows]
        totals[method] = dict(
            found=sum(bool(s["values"]) for s in scores),
            choices=sum(len(s["values"]) for s in scores),
        )
        for k in (
            "checks",
            "solid_pairs",
            "screened",
            "certified",
            "accepted_and_undone",
            "distance_first_checks",
            "can_keep_target",
        ):
            if k in scores[0]:
                totals[method][k] = sum(s[k] for s in scores)
        if reference == "single" or method != "single":
            totals[method]["same_as_reference"] = sum(
                r[method]["values"] == r[reference]["values"] for r in rows
            )
    if reference == "exhaustive":
        totals.update(
            tied=sum(len(r["pair"]["values"]) > 1 for r in rows),
            rescued=sum(bool(r["pair"]["values"]) and not r["single"]["values"] for r in rows),
            kept_target_among_nearest=sum(
                any(x == r["case"]["target"] for x, _ in r["pair"]["values"]) for r in rows
            ),
        )
    return totals


def run(jobs):
    result = dict(learned_weights_sha256=repair12.load()[2])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, fixtures, review, reference in [
            ("paired", list(cases()), pair_review, "exhaustive"),
            ("diagonal", list(repair12_data.diagonal()), diagonal_review, "single"),
        ]:
            require(
                len({graph_digest(c["request"]) for c in fixtures}) == len(fixtures),
                "Repeated request.",
            )
            rows = []
            for row in pool.map(review, fixtures):
                rows.append(row)
                if len(rows) % 6 == 0:
                    print(name, len(rows), "of", len(fixtures), file=sys.stderr, flush=True)
            result[name] = dict(rows=rows, totals=summary(rows, reference))
            print(name, result[name]["totals"], file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(run(args.jobs), indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)
