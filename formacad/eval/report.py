"""Render only aggregate numbers. All comparison tables require six paired rows."""

import argparse
import json
import math
from pathlib import Path

from formacad.eval.baselines import RUNGS, require_ladder

LABELS = (
    "a · Frozen median",
    "b · Box + fitted radius",
    "c · Training neighbour",
    "d · After solver, neutral start",
    "e · Raw network",
    "f · After solver, network start",
)


def table(rows, headers, cells, *, labels=LABELS):
    if set(rows) != set(RUNGS):
        raise ValueError("Incomplete comparison")
    lines = ["| Rung | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(headers)]
    for key, label in zip(RUNGS, labels, strict=True):
        values = cells(rows[key])
        if len(values) != len(headers):
            raise ValueError("Wrong number of metrics")
        lines.append("| " + label + " | " + " | ".join(values) + " |")
    return "\n".join(lines)


def number(value):
    if value is None:
        return "—"
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Invalid aggregate")
    return f"{value:.4f}"


def triple(values):
    if values is None:
        return "—"
    if len(values) != 3:
        raise ValueError("Expected three axes")
    return " / ".join(map(number, values))


def interval(row):
    return f"{number(row['mean'])} [{number(row['low'])}, {number(row['high'])}]"


def counts(done, total):
    if type(done) is not int or type(total) is not int or not 0 <= done <= total:
        raise ValueError("Invalid counts")
    return f"{done}/{total}"


def operating(curve):
    values = []
    for cap in (0.25, 0.50, 1):
        p = max((p for p in curve if p["coverage"] <= cap), key=lambda p: p["coverage"])
        values.append(number(p["coverage"]) + " / " + number(p["risk"]))
    return values


def render(family, foreign, real):
    inside, outside, panel = family["rungs"], foreign["aggregate"], real["rungs"]
    if any(set(rows) != set(RUNGS) for rows in (inside, outside, panel)):
        raise ValueError("Incomplete comparison")
    require_ladder({k: inside[k] for k in RUNGS})
    if not (
        family["legacy_priors"] and foreign["allow_legacy_priors"] and real["legacy_assumptions"]
    ):
        raise ValueError("Missing historical feature disclosure")
    if (
        (family["designs"], family["fits"], foreign["version"]) != (96, 2, "bench_v1")
        or real["attempts"] < 200
        or real["creators"] < 50
        or real["fits"] != 2
    ):
        raise ValueError("Unexpected evaluation population")
    total = real["attempts"] * real["fits"]
    if any(r["attempts"] != 192 for r in inside.values()) or any(
        not r["enabled"] or r["attempts"] != 54 for r in outside.values()
    ):
        raise ValueError("Missing attempts")
    risk_headers = ["≤25%", "≤50%", "≤100%"]
    parts = [
        "### Same family",
        table(
            inside,
            [
                "Measured",
                "Height MAE mm",
                "Radius MAE mm",
                "Exact layout",
                "Exact genus",
                "Diagnostic IoU48",
            ],
            lambda r: [
                counts(r["completed"], r["attempts"]),
                number(r["mae"].get("height_mm", {}).get("mean")),
                number(r["mae"].get("radius_mm", {}).get("mean")),
                number(r["layout"]),
                number(r["genus"]),
                number(r["iou48"]),
            ],
        ),
        "Paired MAE difference from b in mm. Negative favors the row. See the baseline report for remaining dimensions.",
        table(
            inside,
            ["Height pairs", "Δ height", "Radius pairs", "Δ radius"],
            lambda r: [
                value
                for key in ("height_mm", "radius_mm")
                for value in (
                    counts(r["mae"].get(key, {}).get("paired_with_box", 0), r["attempts"]),
                    number(r["mae"].get(key, {}).get("minus_box")),
                )
            ],
        ),
        "Coverage / risk for layout and both dimensions within 0.10 mm, before native abstentions.",
        table(
            inside, risk_headers, lambda r: operating(r["curves"]["all"]["layout_radius_height"])
        ),
        "### Independent OCCT families",
        table(
            outside,
            [
                "Measured",
                "XYZ span MAE mm",
                "Exact Betti",
                "Also caps",
                "Joint pass",
                "Diagnostic IoU48",
            ],
            lambda r: [
                counts(r["measured"], 54),
                triple(r["measured_mae_mm"]),
                counts(r["exact_betti"], 54),
                counts(r["matching_caps_and_betti"], 54),
                counts(r["within_limit"], 54),
                number(r["diagnostic_iou48_zero_on_failure"]),
            ],
        ),
        table(
            outside,
            ["Pairs with b", "Δ XYZ MAE from b, mm"],
            lambda r: [counts(r["matched_box_cases"], 54), triple(r["minus_box_mae_mm"])],
        ),
        "Coverage / risk for the joint pass, including the 0.50 mm limit on each axis.",
        table(outside, risk_headers, lambda r: operating(r["risk_coverage"]["passed"])),
        "### Real meshes forced into the recipe family",
        table(
            panel,
            ["Measured", "XYZ span MAE, normalized", "Exact digital topology", "Section IoU"],
            lambda r: [
                counts(r["scored"], total),
                triple(r["mae_xyz"]),
                interval(r["exact_solid"]),
                interval(r["section_iou"]),
            ],
        ),
        table(
            panel,
            ["Pairs with b", "Δ XYZ MAE from b, normalized"],
            lambda r: [counts(r["paired_box_count"], total), triple(r["mae_minus_box"])],
        ),
        "Coverage / risk for digital topology. Intervals above resample creators.",
        table(panel, risk_headers, lambda r: operating(r["risk"])),
    ]
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("family", "foreign", "real"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        print(render(*(json.loads(path.read_text()) for path in vars(args).values())))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("Missing or incompatible local aggregate reports") from None


if __name__ == "__main__":
    main()
