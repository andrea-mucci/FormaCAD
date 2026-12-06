"""Print only aggregate six-rung tables from a verified private axial study."""

import argparse
import json
from pathlib import Path

from formacad.eval import axial, report

LABELS = (
    "a · Training constant",
    "b · Measured envelope",
    "c · Retrieval",
    "d · After solver, neutral fallback",
    "e · Raw network with measured envelope",
    "f · After solver, learned fallback",
)


def render(result):
    rows = result["rungs"]

    def table(headers, cells):
        return report.table(rows, headers, cells, labels=LABELS)

    def dims(values):
        return " / ".join("—" if x is None else f"{x:.3f}" for x in values)

    def error(row, key, start, end):
        return dims(row[key][start:end]) if row[key] is not None else "—"

    def risk(row):
        n = row["selected"]
        return report.number(row["wrong"] / n if n else None)

    return "\n\n".join(
        [
            table(
                [
                    "Measured",
                    "Genus",
                    "Both operations",
                    "Joint pass",
                    "Validation cutoff selected",
                    "Risk among selected",
                    "Unsupported selected",
                ],
                lambda r: [
                    *[
                        report.counts(r[k], r["attempts"])
                        for k in ("measured", "topology", "operations", "passed", "selected")
                    ],
                    risk(r),
                    report.counts(r["unsupported_selected"], r["unsupported_attempts"]),
                ],
            ),
            table(
                ["XYZ spans MAE", "Diameter / depth MAE", "Blind depth MAE", "XYZ center MAE"],
                lambda r: [
                    error(r, "mae", 0, 3),
                    error(r, "mae", 3, 5),
                    report.number(r["blind_depth_mae"]),
                    error(r, "mae", 5, 8),
                ],
            ),
            table(
                ["Pairs with b", "Δ span MAE", "Δ diameter / depth MAE", "Δ center MAE"],
                lambda r: [
                    report.counts(r["paired"], r["attempts"]),
                    error(r, "minus_box", 0, 3),
                    error(r, "minus_box", 3, 5),
                    error(r, "minus_box", 5, 8),
                ],
            ),
            table(
                ["Coverage / risk ≤25%", "≤50%", "≤100%"],
                lambda r: report.operating(r["risk_curve"]),
            ),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "models", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        axial.verify(**vars(args))
        print(render(json.loads((args.output / "summary.json").read_text())))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError):
        raise SystemExit("Missing or incompatible local study") from None
