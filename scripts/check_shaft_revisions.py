"""Offline inspection of supplied Gen-72 to Gen-74 shaft revisions, independent of decoding.

A correction uses the superseded value as the original. For ordinary and retained
briefs, synthesize the original by adding a fixed offset to one supplied value.
Only geometry-changing edits can be distinguished from stale nominal STEP files.
Print aggregate JSON only. Scratch files are owned and removed by the parent.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import cadquery as cq

from formacad.data import private_io
from formacad.data.design_schema import Program
from formacad.eval import design_revisions
from formacad.inspect import design_checks
from formacad.kernel import deadline, design
from scripts import check_readability


SECONDS_PER_REVISION = 45
_OFFSETS_MM = {
    "diameter": 1.25,
    "length": 3.5,
    "wall": 0.25,
    "height": 1.25,
    "flange": 0.25,
    "clearance": 0.05,
    "tolerance": 0.005,
    "span": 2.5,
    "shell": 0.25,
}
# Independently expected change in each linked value per mm of source change.
_EFFECTS = {
    "diameter": {"bushing.inner_diameter": 1, "housing.inner_diameter": 1},
    "length": {"shaft.projection": 0.5},
    "wall": {"bushing.outer_diameter": 2, "housing.inner_diameter": 2},
    "height": {"bushing.separation": -2},
    "flange": {"shaft.projection": -1},
    "clearance": {"bushing.inner_diameter": 1, "housing.inner_diameter": 2},
    "tolerance": {"fit.min_diametral": -2, "fit.max_diametral": 2},
    "span": {"bushing.separation": 1, "shaft.projection": -0.5},
    "shell": {"housing.outer_diameter": 2},
}
_BUSHING = {"diameter", "wall", "height", "flange", "clearance", "span"}
_SOURCES = {
    "shaft": {"diameter", "length"},
    "housing": {"diameter", "wall", "clearance", "span", "shell"},
    "bushing_lower": _BUSHING,
    "bushing_upper": _BUSHING,
    "spacer": _BUSHING - {"flange"},
}
_CHECKS = (
    "original_direct",
    "original_step",
    "edit_matches_target",
    "linked_edit",
    "edited_direct",
    "edited_step",
    "stale_as_expected",
)
_COUNTS = (
    *_CHECKS,
    "attempted",
    "passed",
    "failed",
    "geometry_edits",
    "metadata_only_edits",
    "stale_rejected",
    "stale_accepted",
    "metadata_only_accepted",
    "timeouts",
    "worker_errors",
    "inspection_errors",
)


@dataclass(frozen=True)
class Revision:
    pair: int
    kind: str
    field: str
    original: Program
    target: Program


def shaft_revisions(*, retention=False, subwords=False):
    source = design_revisions
    if retention and subwords:
        raise ValueError("choose a single shaft panel")
    if subwords:
        from formacad.eval import design_subwords

        source = design_subwords
    elif retention:
        from formacad.eval import design_retention

        source = design_retention
    cases = []
    for row in source.records():
        if row["family"] != "shaft" or row["issue"] != "complete":
            continue
        target = row["target"]
        meta = source.metadata(row["pair"])
        field, kind = meta["field"], meta["kind"]
        if kind == "corrected":
            previous = meta["obsolete"]
        else:
            previous = round(target.values[field] + _OFFSETS_MM[field], 4)
        original = Program(target.ops, {**target.values, field: previous})
        design.validate(original)
        if original == target:
            raise ValueError("unchanged revision")
        cases.append(Revision(row["pair"], kind, field, original, target))
    if len({case.pair for case in cases}) != 96 or Counter(c.kind for c in cases) != {
        "corrected": 32,
        "ordinary": 32,
        "retained": 32,
    }:
        raise ValueError("incomplete shaft revision panel")
    return cases


def _linked_edit(original, edited, field):
    before, after = (
        {link["name"]: link["value"] for link in design.graph(p)["links"]}
        for p in (original, edited)
    )
    delta = edited.values[field] - original.values[field]
    effects = dict(_EFFECTS[field])
    if "spacer" in original.ops and "bushing.separation" in effects:
        effects["spacer.length"] = effects["bushing.separation"]
    return delta != 0 and all(
        math.isclose(after[key] - before[key], factor * delta, abs_tol=1e-9, rel_tol=0)
        for key, factor in effects.items()
    )


def _expected(program, changed=None):
    """Expected component and fit checks, including on an older STEP file."""
    checks = {
        name: changed not in sources
        for name, sources in _SOURCES.items()
        if name != "spacer" or name in program.ops
    }
    fit = changed != "clearance"
    checks.update(topology=True, contacts=True, insertion=True, clearance=fit, worst_case=fit)
    return checks


def _inspect(program, expected, step, stage, row):
    bodies = design.build(program)
    wanted = _expected(expected)
    row[stage + "_direct"] = design_checks.check(expected, bodies) == wanted
    cq.Compound.makeCompound(list(bodies.values())).exportStep(str(step))
    row[stage + "_step"] = design_checks.reopen(expected, step) == wanted


def _stale(case, stale, row):
    # A missing role, invalid topology or unrelated failed check is not evidence
    # that the checker detected this edit. Tolerance has no nominal solid change.
    accepted = stale == _expected(case.target)
    exact = row["original_step"] and stale == _expected(case.target, case.field)
    row["stale_as_expected"] = exact
    if case.field == "tolerance":
        row["metadata_only_accepted"] = exact
    else:
        row["stale_rejected"] = exact and not accepted
        row["stale_accepted"] = accepted


def _worker(case, folder):
    with open(os.devnull, "wb") as silent:
        for fd in (1, 2):
            os.dup2(silent.fileno(), fd)
    row = dict.fromkeys(_CHECKS, False)
    try:
        step = folder / "original.step"
        _inspect(case.original, case.original, step, "original", row)
        edited = design.edit(case.original, **{case.field: case.target.values[case.field]})
        row["edit_matches_target"] = edited == case.target and edited != case.original
        row["linked_edit"] = _linked_edit(case.original, edited, case.field)
        _inspect(edited, case.target, folder / "edited.step", "edited", row)
        _stale(case, design_checks.reopen(case.target, step), row)
    except Exception:
        row["inspection_errors"] = True
    return row


def benchmark(cases):
    by_kind = {}
    for case in cases:
        check_readability.cool()
        counts = by_kind.setdefault(case.kind, Counter(dict.fromkeys(_COUNTS, 0)))
        counts["attempted"] += 1
        counts["metadata_only_edits" if case.field == "tolerance" else "geometry_edits"] += 1
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "step"
            private_io.private_output(folder)
            try:
                row = deadline.bounded(SECONDS_PER_REVISION, _worker, case, folder)
            except TimeoutError:
                counts["timeouts"] += 1
                continue
            except (RuntimeError, OSError):
                counts["worker_errors"] += 1
                continue
        counts.update(row)
        counts["passed"] += int(all(row[k] for k in _CHECKS) and not row.get("inspection_errors"))
    totals = Counter(dict.fromkeys(_COUNTS, 0))
    for counts in by_kind.values():
        counts["failed"] = counts["attempted"] - counts["passed"]
        totals.update(counts)
    return dict(totals, by_kind=by_kind)


def main():
    os.umask(0o077)
    private_io.disable_crash_dumps()
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-74 cross-checks")
    version.add_argument("--retention", action="store_true", help="Gen-73 balanced revisions")
    args = parser.parse_args()
    result = benchmark(shaft_revisions(retention=args.retention, subwords=args.subwords))
    print(json.dumps(result, sort_keys=True))
    return int(result["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
