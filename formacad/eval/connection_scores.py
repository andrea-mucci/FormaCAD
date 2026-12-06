"""Check recovered STEP passages against independent nominal and crossed drawings."""

import formacad.solvers.channel_repair as channel_repair_module
import formacad.inspect.measurements as measurements_module
import formacad.solvers.metric_fit as metric_fit_module
import argparse
import copy
import json
import os
from pathlib import Path

import formacad.inspect.connections as connections_module


# The same individual endpoints still satisfy the unpaired drawing.
def unpaired(rows):
    return dict(
        top=[r["top"] for r in rows],
        bottom=[r["terminal"] for r in rows if r["end"] == "bottom"],
        floors=[r["terminal"] for r in rows if r["end"] == "floor"],
    )


def case(folder, tolerance):
    src, step = folder / "source.step", folder / "draft/part.step"
    review = json.loads((step.parent / "review.json").read_text())
    hashes = list(map(connections_module.digest, (src, step)))
    connections_module.check(hashes == [review["source"], review["step"]], "changed replay")
    expected = connections_module.trace(channel_repair_module.reopen(src))
    shape = channel_repair_module.reopen(step)
    measured = metric_fit_module.measure(shape)
    actual = connections_module.links(shape, measured)
    spec = connections_module.reference(expected, tolerance, 0.1 * tolerance)
    result = connections_module.decide(actual, spec)
    guarded = connections_module.decide(actual, dict(spec, guard_mm=2 * tolerance))
    swaps = []
    for i in range(len(expected)):
        for j in range(i):
            crossed = copy.deepcopy(spec)
            a, b = crossed["channels"][i], crossed["channels"][j]
            for k in ("end", "terminal"):
                a[k], b[k] = b[k], a[k]

            loose = all(
                measurements_module.match(v, measured[k])["passed"]
                for k, v in unpaired(crossed["channels"]).items()
            )
            swaps.append(
                dict(
                    pair=[i, j],
                    unpaired=loose,
                    status=connections_module.decide(actual, crossed)["status"],
                )
            )
    connections_module.check(
        hashes == list(map(connections_module.digest, (src, step))), "changed solids"
    )
    return dict(inputs=hashes, nominal=result, guarded=guarded, swaps=swaps)


def run(study, output):
    source = study / "summary.json"
    before = connections_module.digest(source)
    data = json.loads(source.read_text())
    rows = [
        case(study / str(r["index"]), data["tolerance_mm"]) if r["recovered"] else None
        for r in data["rows"]
    ]
    swaps = [s for r in rows if r for s in r["swaps"]]
    summary = dict(
        attempts=len(rows),
        matched=sum(bool(r and r["nominal"]["status"] == "within_limits") for r in rows),
        held=sum(bool(r and r["guarded"]["status"] == "inside_guard") for r in rows),
        swaps=len(swaps),
        unpaired_accepted=sum(s["unpaired"] for s in swaps),
        crossed_rejected=sum(s["status"] == "outside_limits" for s in swaps),
    )
    connections_module.check(connections_module.digest(source) == before, "changed study")
    with output.open("x") as f:
        json.dump(
            dict(private=True, study=before, summary=summary, rows=rows),
            f,
            indent=2,
            allow_nan=False,
        )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    print(run(**vars(p.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"c": "connections_module"})
