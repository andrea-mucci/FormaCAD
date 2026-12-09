"""Network-free controls for one-edit search, dimension recovery and historical ties."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from formacad.data import camera, programs, readable
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.eval import programs as study, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import program_fit, surface_fit, tool_rays, type_search
from scripts import check_dimension_fit as previous
from scripts.generate_readable import _package_temperature

START = dict(sibling=31_000_000, dimension=31_100_000, replay=10_000_000)
CONFIRM = dict(dimension=31_400_000, sibling=31_500_000)
PILOT = dict(sibling=31_200_000, dimension=31_300_000)


def diagnose(row):
    """Mutually exclusive reasons from the original records, before any replay."""
    if previous.dimensions(row, "fitted"):
        return "pass"
    info = row["fit"]
    if info.get("fit_error"):
        return "fit_error"
    if info["fit_accepted"]:
        diff = study.errors(row["truth"], row["fitted"])
        return "residual_" + max(diff, key=lambda k: max(diff[k]))
    worst = info["trial"] - min(info["initial"], info["pose_only"])
    mean_worse = info["trial_mean"] > min(info["initial_mean"], info["pose_only_mean"])
    return ("tie" if worst == 0 else "worse" if worst > 0 else "better") + (
        "_mean_worse" if mean_worse else "_mean_ok"
    )


def replay(index, row):
    """Hold geometry, samples, fit and controls fixed. Only exact ties can change."""
    info = row["fit"]
    tied = "trial" in info and info["trial"] == min(info["initial"], info["pose_only"])
    result = dict(
        cause=diagnose(row),
        tied=tied,
        saturated=tied and np.isclose(info["trial"], 100 / 49).item(),
        adopted=False,
        before=previous.dimensions(row, "fitted"),
    )
    result["after"] = result["before"]
    if tied:
        code, tri = readable.sample(index)
        require(code == row["truth"], "historical source changed")
        obs = readable.noisy(readable.clean(tri, [5752, index]), [5753, index])
        fitted, revised = program_fit._refine(
            row["start"], obs, 6, tie_break=partial(type_search.better, continuous=True)
        )
        keys = ("initial", "initial_mean", "pose_only", "pose_only_mean", "trial", "trial_mean")
        require(all(revised[k] == info[k] for k in keys), "historical proposal changed")
        result.update(
            adopted=revised["fit_accepted"],
            after=study.close(study.errors(code, fitted)),
            fitted=fitted,
            fit=revised,
        )
    return result


def swap(code, index):
    """Uniform existing paired operation. Jitter every continuous length, preserving angles."""
    choices = [i for i, row in enumerate(code) if row[0] in type_search.SIBLING]
    if not choices:
        return None
    rng = np.random.default_rng([5851, index])
    i = int(rng.choice(choices))
    rows = [r.copy() for r in code]
    rows[i][0] = type_search.SIBLING[rows[i][0]]
    fields = [k for k in surface_fit.variables(rows) if k[2] != "angle"]
    values = np.asarray([rows[a][b] for a, b, _ in fields])
    for trial in range(128):
        start = surface_fit._apply(rows, fields, values + rng.uniform(-1, 1, len(fields)))
        try:
            program.build(start)
        except Exception:
            continue
        return start, trial, code[i][0]
    raise ValueError("no executable swapped start")


def case(kind, index):
    code, tri = readable.sample(index)
    truth, _, clean = scan_frame.capture(code, tri, [5852, index])
    obs = readable.noisy(clean, [5853, index])
    if kind == "sibling":
        try:
            selected = swap(truth, index)
        except ValueError:
            return dict(failure="invalid_start", cuts=sum(row[0] in program.CUTS for row in truth))
        if selected is None:
            return dict(ineligible=True)
        start, retries, source = selected
        require(scan_frame.errors(truth, start) is None, "expected different structure")
    else:
        start, retries = previous.perturb(truth, index)
        source = "dimensions"
    fitted, info = type_search.refine(start, obs, discrete=kind == "sibling")
    diff = scan_frame.errors(truth, fitted)
    return dict(
        truth=truth,
        start=start,
        fitted=fitted,
        fit=info,
        retries=retries,
        source=source,
        cuts=sum(row[0] in program.CUTS for row in truth),
        restored=diff is not None,
        close=scan_frame.close(diff),
        before=scan_frame.close(scan_frame.errors(truth, start)),
        strict_close=scan_frame.close(
            scan_frame.errors(truth, start) if info.get("tie_adopted") else diff
        ),
    )


def worker(job):
    directory, kind, index, history, cool = job
    path = directory / f"{index}.json"
    if path.exists():
        row = json.loads(path.read_text())
        require(row["index"] == index and row["kind"] == kind, "changed case")
        return row
    if cool:
        while (_package_temperature() or 0) >= 93000:
            time.sleep(3)
    start = time.monotonic()
    try:
        if history:
            row = deadline.bounded(
                120, replay, index, json.loads((history / path.name).read_text())
            )
        else:
            row = deadline.bounded(240, case, kind, index)
    except (TimeoutError, RuntimeError) as exc:
        row = dict(failure=type(exc).__name__)
    row.update(index=index, kind=kind, seconds=time.monotonic() - start)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)
    return row


def summary(rows):
    by_cuts = {}
    counts = Counter()
    causes = Counter()
    for row in rows:
        counts["screened"] += 1
        if row.get("ineligible"):
            counts["no_sibling"] += 1
            continue
        info = row.get("fit", {})
        failure = "failure" in row or "failure" in info
        tally = Counter(
            attempted=1,
            failures=int(failure),
            fit_errors=int(info.get("fit_error", False)),
            before=int(row.get("before", False)),
            retried=row.get("retries", 0),
        )
        if row["kind"] == "replay":
            causes[row.get("cause", "failure")] += 1
            for key in ("after", "tied", "saturated", "adopted"):
                tally[key] = int(row.get(key, False))
            tally["lost"] = int(tally["before"] and not tally["after"])
        else:
            for key in ("restored", "close"):
                tally[key] = int(not failure and row.get(key, False))
            if row["kind"] == "dimension":
                tally["strict_close"] = int(not failure and row.get("strict_close", False))
            tally["invalid_start"] = int(row.get("failure") == "invalid_start")
            for key in ("tie_adopted", "changed_type", "tried", "failed_candidates"):
                tally[key] = int(info.get(key, 0))
            group = str(min(row["cuts"], 3)) if "cuts" in row else "unknown"
            by_cuts.setdefault("3-4" if group == "3" else group, Counter()).update(tally)
        counts.update(tally)
    return dict(total=dict(counts), by_cuts=by_cuts, causes=dict(causes))


def binding(kind, start, count, history):
    modules = (
        camera,
        programs,
        readable,
        study,
        scan_frame,
        deadline,
        program,
        program_fit,
        surface_fit,
        tool_rays,
        type_search,
        previous,
    )
    sources = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    old = {p.name: digest(p) for p in history.glob("1*.json")} if history else {}
    return json.dumps(
        dict(
            kind=kind,
            start=start,
            count=count,
            history=old,
            sources={
                str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p) for p in sources
            },
        ),
        sort_keys=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=START)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--history", type=Path, help="local original oracle directory for replay")
    parser.add_argument(
        "--confirm", action="store_true", help="fresh cases after restoring cut-only trials"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", type=int, help="separate exploratory stream")
    parser.add_argument("--no-cooling", action="store_true", help="for a remote server")
    args = parser.parse_args()
    require((args.kind == "replay") == bool(args.history), "history only for replay")
    require(not args.history or args.pilot is None, "no replay pilot")
    start, count = (START[args.kind], 500) if args.pilot is None else (PILOT[args.kind], args.pilot)
    if args.confirm:
        require(args.kind in CONFIRM and args.pilot is None, "confirmation requires a fresh oracle")
        start = CONFIRM[args.kind]
    require(min(count, args.workers) > 0, "positive counts required")
    os.umask(0o077)
    disable_crash_dumps()
    directory = args.directory.resolve()
    require(
        not any((p / ".git").exists() for p in (directory, *directory.parents)),
        "private output only",
    )
    expected = binding(args.kind, start, count, args.history)
    lock = directory / "binding.json"
    if not directory.exists():
        private_output(directory)
        lock.write_text(expected)
    require(lock.read_text() == expected, "different experiment")
    camera.render(np.eye(3)[None], dict(center_mm=np.zeros(3), pitch_mm=1.0))
    tool_rays._cost(np.empty((0, 8)), np.empty((0, 2)), 0, 1.0, 1.0, 0.0, 0.0)
    indices = (
        iter(range(start, start + 100000))
        if args.kind == "sibling"
        else (i for i, _ in previous.indices(start, count))
    )
    rows = []
    remaining = count
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        while remaining:
            jobs = [
                (directory, args.kind, next(indices), args.history, not args.no_cooling)
                for _ in range(min(remaining, 4 * args.workers))
            ]
            for row in pool.map(worker, jobs):
                rows.append(row)
                remaining -= int(not row.get("ineligible"))
            print(json.dumps(summary(rows)["total"]), flush=True)
    require(
        lock.read_text() == binding(args.kind, start, count, args.history),
        "sources changed while running",
    )
    payload = json.dumps(summary(rows), indent=2)
    (directory / "summary.json").write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
