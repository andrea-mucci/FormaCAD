"""Freeze the paired Gen-60 resolution control before training."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from formacad.data.private_io import read_unique
from formacad.eval import resolution
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import check_readability as common


def run(job):
    folder, index = job
    path = folder / f"{index}.json"
    if not path.exists():
        common.cool()
        common.freeze(path, deadline.bounded(180, resolution.oracle, index))
    return read_unique(path)


def digest(folder):
    """Bind the complete ordered range, including designs without sibling cuts."""
    value = hashlib.sha256()
    rows = []
    for index in range(resolution.START, resolution.START + resolution.COUNT):
        path = folder / f"{index}.json"
        value.update(bytes.fromhex(common.digest(path)))
        rows.append(read_unique(path))
    seal = dict(first=resolution.START, count=len(rows), sha256=value.hexdigest())
    return seal, resolution.summary(rows)


def freeze_inputs(folder):
    seal, result = digest(folder)
    require(result == read_unique(folder / "summary.json"), "oracle tally mismatch")
    common.freeze(folder / "seal.json", seal)


def verified(folder):
    seal, result = digest(folder)
    require(
        seal == read_unique(folder / "seal.json")
        and result == read_unique(folder / "summary.json"),
        "changed resolution control",
    )
    return result


def rebuild(index):
    """Audit the small stepped stratum with two independent OCCT rebuilds.

    Here the reference image is used only to simulate observations. Both hypotheses
    use program.triangles. Also score without dropped returns or with the historical
    0.05 mm band. These diagnostics cannot influence Rule 5.
    """
    import numpy as np
    from formacad.data import camera, readable
    from formacad.eval import scan_frame
    from formacad.kernel import program
    from formacad.solvers import local_search, program_fit, type_search

    seed = [60, index]
    code, mesh = readable.sample(index)
    matrix, shift = scan_frame.pose(mesh, seed)
    _, target, low = scan_frame.capture(code, mesh, seed)
    positions = [
        i
        for i, row in enumerate(code)
        if resolution.FAMILIES.get(row[0]) == "step"
        and resolution.size(row, float(low["pitch_mm"])) == "<8"
    ]
    result = {"n": len(positions)}
    try:
        rebuilt = program.triangles(code) @ matrix.T + shift
    except (ValueError, RuntimeError):
        return dict(result, truth_failed=len(positions))
    for label, render, clean in (
        ("128", camera.render, low),
        ("256", resolution.native256, resolution.native256(target, low)),
    ):
        obs = program_fit.observed(readable.noisy(clean, seed))
        truth = program_fit.observed(render(rebuilt, low))
        observed = program_fit.observed(clean)
        keep = ~(observed[1] & ~obs[1])

        def kept(images):
            return tuple(x[keep] for x in images)

        result[label + "_identical"] = int(
            all(np.array_equal(a, b) for a, b in zip(truth, observed, strict=True))
        )
        for i in positions:
            swap = [row.copy() for row in code]
            swap[i][0] = type_search.SIBLING[code[i][0]]
            try:
                mesh = program.triangles(swap)
            except (ValueError, RuntimeError):
                result[label + "_failed"] = result.get(label + "_failed", 0) + 1
                continue
            other = program_fit.observed(render(mesh @ matrix.T + shift, low))
            for suffix, score in (
                ("_all", resolution.compare(obs, truth, other)),
                ("_band", local_search.compare(*obs, other, truth, True)),
                ("_kept", resolution.compare(kept(obs), kept(observed), kept(other))),
                ("_rebuilt_kept", resolution.compare(kept(obs), kept(truth), kept(other))),
            ):
                result[label + suffix] = result.get(label + suffix, 0) + int(score["margin"] > 0)
                key = label + suffix + "_strong"
                result[key] = result.get(key, 0) + int(score["margin"] > 0.2)
    return result


def audit_one(job):
    folder, index = job
    path = folder / f"rebuild-{index}.json"
    if not path.exists():
        common.cool()
        common.freeze(path, deadline.bounded(180, rebuild, index))
    return read_unique(path)


def audit(folder, workers):
    from collections import Counter

    reference = verified(folder)["bins"]["step/<8"]["n"]
    jobs = []
    for index in range(resolution.START, resolution.START + resolution.COUNT):
        rows = read_unique(folder / f"{index}.json")
        if any(row["family"] == "step" and row["size"] == "<8" for row in rows):
            jobs.append((folder, index))
    totals = Counter(designs=len(jobs))
    for row in common.pooled(audit_one, jobs, workers, common.warm):
        totals.update(row)
    require(totals["n"] == reference, "missing tiny stepped cuts")
    common.freeze(folder / "tiny-check.json", dict(totals))
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--check-tiny",
        action="store_true",
        help="Rebuild the tiny stepped stratum after freezing the primary decision",
    )
    args = parser.parse_args()
    os.umask(0o077)
    folder = args.root / "resolution"
    require(
        not any((path / ".git").exists() for path in (folder.resolve(), *folder.resolve().parents)),
        "private output required",
    )
    folder.mkdir(parents=True, exist_ok=True)
    if args.check_tiny:
        print(json.dumps(audit(folder, args.workers), sort_keys=True))
        raise SystemExit(0)
    jobs = ((folder, resolution.START + i) for i in range(resolution.COUNT))
    result = resolution.summary(list(common.pooled(run, jobs, args.workers, common.warm)))
    common.freeze(folder / "summary.json", result)
    freeze_inputs(folder)
    print(json.dumps(verified(folder), sort_keys=True))
