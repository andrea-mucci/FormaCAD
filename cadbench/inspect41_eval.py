"""Replay individual inspection limits and deliberately impossible measurements on recovered STEP."""

import argparse
import json
import os
from pathlib import Path

from . import inspect41 as check_drawing, profile41 as p


def interval(x, t):
    return [x - t, x + t]


def drawing(nominal, t):
    spec = {
        "box": {
            k: interval(v, t)
            for k, v in zip(
                check_drawing.BOX,
                [*nominal["bounds"][0], *nominal["bounds"][1], *nominal["spans"]],
                strict=True,
            )
        }
    }
    for k in p.audit.GROUPS:
        spec[k] = [
            {name: interval(v, t) for name, v in zip(check_drawing.FEATURE, row, strict=True)}
            for row in reversed(nominal[k])
        ]
    height = nominal["spans"][2]
    spec["web"] = dict(minimum_mm=0.01, z_mm=[height * h for h in (0.45, 0.63, 0.87)])
    return spec


def run(study, output):
    source = study / "summary.json"
    before = p.digest(source)
    meta = json.loads(source.read_text())
    output.mkdir(parents=True)
    rows = []
    for row in meta["rows"]:
        folder = study / str(row["index"])
        if not row["recovered"]:
            rows.append(dict(status="no_draft"))
            continue
        nominal = p.audit.measure(p.audit.repair29.reopen(folder / "source.step"))
        step = folder / "draft/part.step"
        review = json.loads((step.parent / "review.json").read_text())
        p.check(
            review["step"] == p.digest(step)
            and review["source"] == p.digest(folder / "source.step"),
            "changed replay files",
        )
        shape = p.audit.repair29.reopen(step)
        spec = drawing(nominal, meta["tolerance_mm"])
        report = check_drawing.evaluate(shape, spec)
        gap = report["checks"]["web"]["minimum_mm"]
        bad_web = dict(web=dict(spec["web"], minimum_mm=gap + 0.1))
        # Shift every allowable center by more than the entire part width.
        bad_position = dict(
            top=[dict(x=interval(x[0] + 2 * nominal["spans"][0], 0.01)) for x in nominal["top"]]
        )
        # Move a drawing limit one micron to each side of the measured height.
        actual_height = report["measured"]["spans"][2]

        def height_passes(offset):
            limits = [actual_height - 0.05, actual_height + offset]
            return check_drawing.evaluate(shape, dict(box=dict(span_z=limits)))["passed"]

        result = dict(
            inside_limit=height_passes(0.001),
            blocked_outside=not height_passes(-0.001),
            index=row["index"],
            status="pass" if report["passed"] else "outside_limits",
            observed_gap_mm=gap,
            blocked_web=not check_drawing.evaluate(shape, bad_web)["passed"],
            blocked_position=not check_drawing.evaluate(shape, bad_position)["passed"],
        )
        p.organic16.write(output / (str(row["index"]) + ".json"), report)
        rows.append(result)
    p.check(before == p.digest(source), "changed study")
    summary = dict(
        attempts=len(rows),
        passed=sum(r["status"] == "pass" for r in rows),
        inspected=sum(r["status"] != "no_draft" for r in rows),
        **{
            k: sum(r.get(k, False) for r in rows)
            for k in ("blocked_web", "blocked_position", "inside_limit", "blocked_outside")
        },
    )
    p.organic16.write(
        output / "summary.json", dict(private=True, study=before, summary=summary, rows=rows)
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    print(run(**vars(parser.parse_args())))
