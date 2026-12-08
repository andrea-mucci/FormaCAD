"""Private, network-free dimension recovery on fresh one- and two-cut programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np

from formacad.data import programs, readable, camera
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.eval import readability, programs as scoring
from formacad.kernel import program, deadline
from formacad.kernel.deadline import bounded
from formacad.solvers import program_fit, surface_fit, tool_rays
from scripts.generate_readable import _package_temperature


def indices(start, count):
    # The generator fixes cut count before retrying placements.
    while count:
        n = sum(r[0] in program.CUTS for r in programs.compose(start))
        if n in (1, 2):
            yield start, n
            count -= 1
        start += 1


def perturb(code, seed):
    """Condition independent uniform perturbations on an executable starting draft."""
    rng = np.random.default_rng([5751, seed])
    fields = [
        k
        for k in surface_fit.variables(code)
        if code[k[0]][0] in (*program.CUTS, *program.PATTERNS)
    ]
    for retry in range(128):
        trial = surface_fit._apply(
            code, fields, [code[i][j] + rng.uniform(-3, 3) for i, j, _ in fields]
        )
        try:
            program.build(trial)
            return trial, retry
        except Exception:
            continue
    raise ValueError("could not construct a perturbed start")


def case(index, count):
    code, tri = readable.sample(index)
    if sum(r[0] in program.CUTS for r in code) != count:
        raise ValueError("changed cut count")
    obs = readable.noisy(readable.clean(tri, [5752, index]), [5753, index])
    start, retries = perturb(code, index)
    fitted, info = program_fit.refine(start, obs)
    return dict(
        truth=code,
        start=start,
        fitted=fitted,
        retries=retries,
        fit=info,
        before=readability.grade(code, start, tri),
        after=readability.grade(code, fitted, tri),
    )


def worker(job):
    directory, index, count = job
    path = directory / f"{index}.json"
    if not path.exists():
        # Cool between cases, outside the fixed evaluation deadlines.
        while (_package_temperature() or 0) >= 93000:
            time.sleep(3)
        try:
            row = bounded(120, case, index, count)
        except (RuntimeError, TimeoutError) as exc:
            row = dict(
                failure=type(exc).__name__, before=readability.empty(), after=readability.empty()
            )
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(index=index, cuts=count, **row), allow_nan=False))
        tmp.replace(path)
    row = json.loads(path.read_text())
    if (row["index"], row["cuts"]) != (index, count):
        raise ValueError("changed case")
    return row


def dimensions(row, key):
    if "failure" in row:
        return False
    return scoring.close(scoring.errors(row["truth"], row[key]))


def summary(rows):
    out = {}
    for n in (1, 2, None):
        part = [r for r in rows if n is None or r["cuts"] == n]
        out[str(n or "all")] = dict(
            attempted=len(part),
            failed=sum("failure" in r for r in part),
            initial_dimensions=sum(dimensions(r, "start") for r in part),
            fitted_dimensions=sum(dimensions(r, "fitted") for r in part),
            redrawn=sum(r.get("retries", 0) for r in part),
            fit_errors=sum(r.get("fit", {}).get("fit_error", False) for r in part),
            changed=sum(r.get("fit", {}).get("fit_accepted", False) for r in part),
            **{
                stage: {k: sum(r[stage][k] for r in part) for k in readability.empty()}
                for stage in ("before", "after")
            },
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pilot", type=int, help="separate exploratory stream")
    args = parser.parse_args()
    disable_crash_dumps()
    os.umask(0o077)
    directory = args.directory.resolve()
    if any((p / ".git").exists() for p in (directory, *directory.parents)):
        parser.error("private destination required")
    start, count = (10000000, 500) if args.pilot is None else (8000000, args.pilot)
    if count < 1 or args.workers < 1:
        parser.error("positive counts required")
    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                programs,
                readable,
                readability,
                program,
                program_fit,
                surface_fit,
                tool_rays,
                camera,
                deadline,
                scoring,
            )
        ],
    ]
    binding = json.dumps(
        dict(
            start=start,
            count=count,
            source={
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
        ),
        sort_keys=True,
    )
    if not directory.exists():
        private_output(directory)
        (directory / "binding.json").write_text(binding)
    if (directory / "binding.json").read_text() != binding:
        raise ValueError("different experiment")
    camera.render(np.eye(3)[None], dict(center_mm=np.zeros(3), pitch_mm=1.0))
    tool_rays._cost(np.empty((0, 8)), np.empty((0, 2)), 0, 1.0, 1.0, 0.0, 0.0)
    jobs = [(directory, i, n) for i, n in indices(start, count)]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = list(pool.map(worker, jobs))
    result = json.dumps(summary(rows), indent=2)
    (directory / "summary.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
