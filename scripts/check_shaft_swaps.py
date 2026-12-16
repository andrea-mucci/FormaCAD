"""Offline inspection of supplied shaft twins. Print aggregate JSON only.

Each isolated job checks both directions from scratch. The parent owns the
scratch directory so even a hard timeout leaves no exchange files behind.
This tests drawing edits and the native checker, independently of text decoding.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile

import cadquery as cq

from formacad.data import private_io
from formacad.eval import design_pairs
from formacad.inspect import design_checks
from formacad.kernel import deadline, design
from scripts import check_readability


SECONDS_PER_PAIR = 45
_CHECKS = (
    "original_direct",
    "original_step",
    "edit_matches_twin",
    "edited_direct",
    "edited_step",
    "same_housing_od",
    "stale_rejected",
    "stale_identifies_changed_parts",
    "stale_preserves_fit",
)


def _inspect(program, expected, step, stage, row):
    bodies = design.build(program)
    diameter = bodies["housing"].BoundingBox().xlen
    checks = design_checks.check(expected, bodies)
    row[stage + "_direct"] = bool(checks) and all(checks.values())
    cq.Compound.makeCompound(list(bodies.values())).exportStep(str(step))
    reopened = design_checks.reopen(expected, step)
    row[stage + "_step"] = bool(reopened) and all(reopened.values())
    return diameter


def _direction(original, twin, folder):
    row = dict.fromkeys(_CHECKS, False)
    try:
        folder.mkdir()
        step = folder / "original.step"
        before = _inspect(original, original, step, "original", row)
        edited = design.edit(original, wall=original.values["shell"], shell=original.values["wall"])
        row["edit_matches_twin"] = edited == twin and original != twin
        after = _inspect(edited, twin, folder / "edited.step", "edited", row)
        row["same_housing_od"] = math.isclose(before, after, abs_tol=1e-6, rel_tol=0)

        # A failed import, corrupt topology or unrelated solid cannot earn
        # credit as rejection of a stale internal dimension.
        stale = design_checks.reopen(twin, step)
        changed = {"housing", "bushing_lower", "bushing_upper"}
        if "spacer" in original.ops:
            changed.add("spacer")
        row["stale_rejected"] = row["original_step"] and any(stale[k] is False for k in changed)
        row["stale_identifies_changed_parts"] = all(stale[k] is False for k in changed)
        row["stale_preserves_fit"] = all(
            stale[k] for k in ("topology", "shaft", "clearance", "worst_case")
        )
        row["stale_accepted"] = bool(stale) and all(stale.values())
    except Exception:
        row["inspection_errors"] = True
    return row


def _worker(left, right, folder):
    # Only the bounded child redirects native CAD messages. Results travel
    # over deadline.bounded's separate anonymous pipe.
    with open(os.devnull, "wb") as silent:
        for fd in (1, 2):
            os.dup2(silent.fileno(), fd)
    return (
        _direction(left, right, folder / "forward"),
        _direction(right, left, folder / "reverse"),
    )


def shaft_twins(*, scope=False, grounding=False):
    if grounding:
        from formacad.eval import design_attribution as challenge
    elif scope:
        from formacad.eval import design_references as challenge
    else:
        challenge = design_pairs
    drawings = {
        r["pair"]: r["target"]
        for r in challenge.records()
        if r["family"] == "shaft" and r["target"] is not None
    }
    pairs = [(i, j) for i, j in challenge.swaps() if i in drawings or j in drawings]
    if len(drawings) != 96 or sorted(i for pair in pairs for i in pair) != sorted(drawings):
        raise ValueError("incomplete shaft twin panel")
    return [(drawings[i], drawings[j]) for i, j in pairs]


def benchmark(pairs):
    totals = Counter(
        dict.fromkeys(
            (
                *_CHECKS,
                "pairs",
                "both_directions_passed",
                "attempted",
                "passed",
                "failed",
                "timeouts",
                "worker_errors",
                "inspection_errors",
                "stale_accepted",
            ),
            0,
        )
    )
    for left, right in pairs:
        check_readability.cool()
        totals["pairs"] += 1
        totals["attempted"] += 2
        with tempfile.TemporaryDirectory() as name:
            try:
                rows = deadline.bounded(SECONDS_PER_PAIR, _worker, left, right, Path(name))
            except TimeoutError:
                totals["timeouts"] += 2
                continue
            except (RuntimeError, OSError):
                totals["worker_errors"] += 2
                continue
        passed = 0
        for row in rows:
            totals.update(row)
            passed += int(all(row[k] for k in _CHECKS) and not row.get("inspection_errors"))
        totals["passed"] += passed
        totals["both_directions_passed"] += int(passed == 2)
    totals["failed"] = totals["attempted"] - totals["passed"]
    return dict(totals)


def main():
    os.umask(0o077)
    private_io.disable_crash_dumps()
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--grounding", action="store_true", help="use the Gen-71 attribution panel"
    )
    version.add_argument("--scope", action="store_true", help="use the Gen-70 reference panel")
    args = parser.parse_args()
    result = benchmark(shaft_twins(scope=args.scope, grounding=args.grounding))
    print(json.dumps(result, sort_keys=True))
    return int(result["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
