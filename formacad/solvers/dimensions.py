"""Apply explicit drawing dimensions to a reviewed fluted recipe and check the reopened STEP."""

import formacad.solvers.channel_repair as channel_repair_module
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import formacad.kernel.channel_step as channel_step_module
import formacad.data.sources as sources_module
import formacad.data.fluted as fluted_module
import formacad.solvers.metric_fit as metric_fit_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check

FIELDS = {"span_x", "span_y", "height", "top_width_x", "floor_z"}


def values(measured):
    x, y, z = measured["spans"]
    result = dict(
        span_x=[x],
        span_y=[y],
        height=[z],
        top_width_x=[v[3] for v in measured["top"]],
        floor_z=[v[2] for v in measured["floors"]],
    )
    return result


def validate(target, tolerance):
    check(
        type(target) is dict and target and set(target) <= FIELDS, "unknown or missing dimensions"
    )
    check(
        all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in (*target.values(), tolerance)
        ),
        "expected positive finite millimetres",
    )


def constrain(recipe, target):
    # Independent axis scaling is exact for this spline family before kernel tolerances.
    old = values(metric_fit_module.nominal(recipe))
    sx = target.get("span_x", old["span_x"][0]) / old["span_x"][0]
    sy = target.get("span_y", old["span_y"][0]) / old["span_y"][0]
    r = dict(
        recipe,
        radius_mm=recipe["radius_mm"] * sx,
        aspect=recipe["aspect"] * sy / sx,
        height_mm=target.get("height", recipe["height_mm"]),
    )
    if "floor_z" in target:
        check(old["floor_z"], "no blind floor to constrain")
        r["floor_fraction"] = target["floor_z"] / r["height_mm"]
    if "top_width_x" in target:
        r["bore_fraction"] *= target["top_width_x"] / (sx * old["top_width_x"][0])
    return r


def run(record, target, tolerance, output, *, confirmed_through=None, previous_review=None):
    validate(target, tolerance)
    check(not output.exists(), "choose a new output")
    before = digest(record)
    recipe = json.loads(record.read_text(), object_pairs_hook=sources_module.unique)["recipe"]
    if confirmed_through is not None:
        check(
            type(confirmed_through) is int and 0 <= confirmed_through <= recipe["channels"],
            "invalid confirmed through count",
        )
        recipe = dict(recipe, through=confirmed_through)
    r = constrain(recipe, target)
    meta, _ = fluted_module.sample(r)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "proposal"
        stage.mkdir(mode=0o700)
        step = stage / "part.step"
        channel_step_module.export(r, meta, step)
        actual = metric_fit_module.measure(channel_repair_module.reopen(step))
        check(
            actual["genus"] == r["through"] and len(actual["top"]) == r["channels"],
            "wrong topology",
        )
        observed = values(actual)
        errors = {k: [x - v for x in observed[k]] for k, v in target.items()}
        check(
            all(row and all(abs(x) <= tolerance for x in row) for row in errors.values()),
            "requested dimensions outside tolerance",
        )
        check(digest(record) == before, "changed source")
        sources_module.write(
            stage / "record.json", dict(recipe=r, mesh=meta, origin="dimensioned40")
        )
        report = dict(
            private=True,
            review_required=True,
            source=before,
            record=digest(stage / "record.json"),
            previous_review=previous_review,
            confirmed_through=confirmed_through,
            requested_mm=target,
            tolerance_mm=tolerance,
            measured=actual,
            signed_errors_mm=errors,
            step=digest(step),
        )
        sources_module.write(stage / "review.json", report)
        stage.rename(output)
    return report


def revise(folder, count, output):
    """Replay the original drawing constraints on a separately confirmed channel edit."""
    review = folder / "review.json"
    paths = (review, folder / "record.json", folder / "part.step")
    before = [digest(p) for p in paths]
    info = json.loads(review.read_text(), object_pairs_hook=sources_module.unique)
    check(
        info["review_required"] is True and before[1:] == [info["record"], info["step"]],
        "changed dimensioned proposal",
    )
    check(type(count) is int, "confirm a channel count")
    check(not output.exists(), "choose a new output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "checked"
        result = run(
            paths[1],
            info["requested_mm"],
            info["tolerance_mm"],
            stage,
            confirmed_through=count,
            previous_review=before[0],
        )
        check(
            before == [digest(p) for p in paths] and result["source"] == before[1],
            "changed proposal",
        )
        stage.rename(output)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "dimensions", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tolerance-mm", type=float, required=True)
    a = p.parse_args()
    target = json.loads(a.dimensions.read_text(), object_pairs_hook=sources_module.unique)
    print(run(a.record, target, a.tolerance_mm, a.output)["signed_errors_mm"])


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "multi29_step": "channel_step_module",
        "organic16": "sources_module",
        "organic28": "fluted_module",
        "audit": "metric_fit_module",
    },
)
