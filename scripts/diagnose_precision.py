"""Private, development-only Gen-60 field ablations. Print counts only.

For each matched field, an accurate discarded alternative is a rejection.
If no such alternative exists, flag missing observable signal, a start
outside the search box, then test a one-coordinate rescue on the fitting
rays with all other fitted quantities frozen. This last test distinguishes
a demonstrably suboptimal solution from an ambiguous or coupled error.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from formacad.data import camera, readable
from formacad.eval import detail_study, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import local_search, precision, program_fit, surface_fit, type_search
from scripts import check_readability as common, detail_panel, robust_panel


def matched(truth, draft):
    """Use the benchmark assignment including pattern values, retaining row indices."""

    def groups(code):
        groups = defaultdict(list)
        for i, block in surface_fit._blocks(code):
            row = block[0]
            if row[0] != "countersink":
                continue
            key = row[1], bool(row[5]), tuple(block[1][:2]) if len(block) > 1 else ()
            values = row[2:] + (block[1][2:] if len(block) > 1 else [])
            groups[key].append((i, values))
        return groups

    left, right = map(groups, (truth, draft))
    result = {}
    if truth[0][0] == "revolve":
        result[0] = 0
    for key, group in left.items():
        a, b = [np.array([v for _, v in g]) for g in (group, right[key])]
        ii, jj = linear_sum_assignment(abs(a[:, None] - b[None]).sum(2))
        for i, j in zip(ii, jj, strict=True):
            result[group[i][0]] = right[key][j][0]
    return result


def visibility(scene, index, truth):
    if not any(r[0] == "countersink" for r in truth):
        return {}
    code, tri = readable.sample(index)
    matrix, shift = scan_frame.pose(tri, [60, index])
    require(scan_frame.label(code, matrix, shift) == truth, "changed development label")

    def image(candidate):
        moved = program.triangles(candidate) @ matrix.T + shift
        frame = {k: scene.obs[k] for k in ("center_mm", "pitch_mm")}
        return program_fit.observed(camera.render(moved, frame))

    base = image(code)
    controls = {}
    for i, row in enumerate(code):
        if row[0] != "countersink":
            continue
        size = detail_study.size(row, float(scene.obs["pitch_mm"]))
        result = controls[i] = dict(size=size, attempt=1)
        for delta in (1, -1):
            trial = deepcopy(code)
            trial[i][7] += delta
            try:
                changed = image(trial)
            except Exception:
                continue
            score = local_search.compare(scene.depth, scene.seen, base, changed, ~scene.fit)
            result.update(
                valid=1,
                negative=int(delta < 0),
                changed=int(score["n"] > 0),
                better=int(score["old"] < score["new"]),
            )
            break
    return controls


def diagnose(index, truth, code, obs, after):
    scene = type_search.Scene(obs)
    controls = {} if after else visibility(scene, index, truth)
    result = dict(visibility=list(controls.values()), fields=[])
    if not code:
        return result
    raw = precision.decode(code)
    result["clamped"] = int(raw != code)
    start, _, repair = local_search.repair(raw)
    result["executable"] = int(start is not None and repair is None)
    if start is None or scan_frame.errors(truth, start) is None:
        return result
    if not any(row[0] in ("countersink", "revolve") for row in truth):
        return result
    base, info = (precision.continuous if after else local_search.continuous)(scene, start)
    assignment = matched(truth, base.code)
    for i, k in assignment.items():
        j = 7 if i else 2
        target = truth[i][j]
        err = abs(base.code[k][j] - target)
        row = dict(field=truth[i][0], miss=int(err > 1), error_mm=err)
        result["fields"].append(row)
        if err <= 1 or after:
            continue
        accurate = any(
            abs(t["code"][matched(truth, t["code"])[i]][j] - target) <= 1 for t in info["trials"]
        )
        initial = start[matched(truth, start)[i]][j]
        if accurate:
            row["cause"] = "rejected"
        elif i and controls[i].get("valid") and not controls[i]["changed"]:
            row["cause"] = "not_observable"
        elif abs(initial - target) > (14 if i else 16) + 1:
            row["cause"] = "start_outside_box"
        else:
            trial = deepcopy(base.code)
            trial[k][j] = target
            try:
                fixed = scene.render(trial, base.tilt)
                row["cause"] = (
                    "wrong_minimum" if fixed.cost + 1e-10 < base.cost else "coupled_or_ambiguous"
                )
            except Exception:
                row["cause"] = "coupled_invalid"
    return result


def _one(job):
    root, output, i, after = job
    key = detail_panel.key("dev", i)
    path = root / "scores/base5900" / (key + ".draft")
    draft = common.read_unique(path)
    saved = output / (key + ".json")
    if not saved.exists():
        meta, obs, _ = detail_panel.read(root, key, draft["sha"])
        require(meta["panel"] == "dev", "development only")
        try:
            row = deadline.bounded(
                180,
                diagnose,
                robust_panel.START["dev"] + i,
                meta["truth"],
                draft.get("passes", [None])[-1],
                obs,
                after,
            )
        except (TimeoutError, RuntimeError) as exc:
            row = dict(failure=type(exc).__name__)
        common.freeze(saved, dict(sha=draft["sha"], **row))
    row = common.read_unique(saved)
    require(row["sha"] == draft["sha"], "changed capture")
    return row


def _rows(root, output, after, wait, workers):
    # Warm before forking to keep the numerical libraries shared. These CPU
    # workers never initialize CUDA. Check temperature before every batch.
    common.warm()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for first in range(0, robust_panel.SIZE["dev"], workers):
            jobs = []
            for i in range(first, min(first + workers, robust_panel.SIZE["dev"])):
                key = detail_panel.key("dev", i)
                path = root / "scores/base5900" / (key + ".draft")
                while wait and not path.exists():
                    time.sleep(2)
                jobs.append((root, output, i, after))
            if any(
                not (output / (detail_panel.key("dev", i) + ".json")).exists()
                for _, _, i, _ in jobs
            ):
                common.cool()
            yield from pool.map(_one, jobs)


def run(root, after, wait=False, workers=1):
    output = root / "precision" / ("after" if after else "before")
    common.folder(output)
    counts = Counter()
    observations = defaultdict(Counter)
    fields = defaultdict(Counter)
    for row in _rows(root, output, after, wait, workers):
        counts.update(
            attempt=1,
            failed=int("failure" in row),
            clamped=row.get("clamped", 0),
            executable=row.get("executable", 0),
        )
        for control in row.get("visibility", []):
            observations[control.pop("size")].update(control)
        for detail in row.get("fields", []):
            stat = fields[detail["field"]]
            stat.update(n=1, miss=detail["miss"], absolute_error_sum_mm=detail["error_mm"])
            if "cause" in detail:
                stat[detail["cause"]] += 1
    return dict(counts=counts, visibility=observations, fields=fields)


def compare_saved(root):
    """Reuse the actual continuous (pre-edit) dev fits without a second solve."""
    seal = common.read_unique(root / "dev.json")
    require(
        set(seal) == {detail_panel.key("dev", i) for i in range(robust_panel.SIZE["dev"])},
        "wrong panel",
    )
    totals = defaultdict(Counter)
    unpaired = 0
    for key, sha in seal.items():
        before = common.read_unique(root / "precision/before" / (key + ".json"))
        row = common.read_unique(root / "scores/base5900/gates" / (key + ".json"))
        require(before["sha"] == sha == row["sha"] and row["panel"] == "dev", "changed panel")
        trial = row["fit"].get("replay", {}).get("continuous", {})
        if "failure" in before or not trial.get("exact"):
            unpaired += len(before.get("fields", []))
            continue
        truth = row["truth"]
        code = trial["code"]
        ids = matched(truth, code)
        require(len(ids) == len(before["fields"]), "changed matched field count")
        for (i, k), old in zip(ids.items(), before["fields"], strict=True):
            require(old["field"] == truth[i][0], "changed match order")
            stat = totals[old["field"]]
            j = 7 if i else 2
            error = abs(code[k][j] - truth[i][j])
            stat.update(
                n=1,
                before=old["miss"],
                after=int(error > 1),
                gained=int(old["miss"] and error <= 1),
                lost=int(not old["miss"] and error > 1),
                before_error_sum_mm=old["error_mm"],
                after_error_sum_mm=error,
            )
    return dict(designs=len(seal), unpaired_fields=unpaired, paired=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--after", action="store_true", help="Recompute revised fits independently")
    group.add_argument(
        "--compare-saved",
        action="store_true",
        help="Compare original fits to saved edit-gate development rows",
    )
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    result = (
        compare_saved(args.root)
        if args.compare_saved
        else run(args.root, args.after, args.wait, args.workers)
    )
    print(json.dumps(result, sort_keys=True))
