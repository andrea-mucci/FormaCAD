"""Check recovered STEP passages against independent nominal and crossed drawings."""

import argparse
import copy
import json
import os
from pathlib import Path

from . import channel42 as c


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
    hashes = list(map(c.digest, (src, step)))
    c.check(hashes == [review["source"], review["step"]], "changed replay")
    expected = c.trace(c.audit.repair29.reopen(src))
    shape = c.audit.repair29.reopen(step)
    measured = c.audit.measure(shape)
    actual = c.links(shape, measured)
    spec = c.reference(expected, tolerance, 0.1 * tolerance)
    result = c.decide(actual, spec)
    guarded = c.decide(actual, dict(spec, guard_mm=2 * tolerance))
    swaps = []
    for i in range(len(expected)):
        for j in range(i):
            crossed = copy.deepcopy(spec)
            a, b = crossed["channels"][i], crossed["channels"][j]
            for k in ("end", "terminal"):
                a[k], b[k] = b[k], a[k]

            loose = all(
                c.drawing.match(v, measured[k])["passed"]
                for k, v in unpaired(crossed["channels"]).items()
            )
            swaps.append(
                dict(pair=[i, j], unpaired=loose, status=c.decide(actual, crossed)["status"])
            )
    c.check(hashes == list(map(c.digest, (src, step))), "changed solids")
    return dict(inputs=hashes, nominal=result, guarded=guarded, swaps=swaps)


def run(study, output):
    source = study / "summary.json"
    before = c.digest(source)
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
    c.check(c.digest(source) == before, "changed study")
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
