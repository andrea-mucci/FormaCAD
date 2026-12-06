"""Paired full-view reconstruction through STEP, measured against protected sources."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import re
from pathlib import Path

import numpy as np

from . import aperture39, benchmark33, grid28, loft19_eval, observations23, organic16
from . import organic37_benchmark, organic37_capture, repair29, topology38
from .organic16_mesh import check, targets

ARMS = {"coarse": 32, "linear": 64, "adaptive": 64}


def summarize(rows, arms=ARMS):
    check(rows and len({r["mesh"] for r in rows}) == len(rows), "empty or duplicate cohort")
    result = dict(attempts=len(rows), projects=len({r["project"] for r in rows}))
    for arm in arms:
        valid = [r[arm] for r in rows if r[arm]["score"] is not None]
        total = sum(v["score"]["iou"] for v in valid)
        result[arm] = dict(
            returned=len(valid),
            mean_all=total / len(rows),
            mean_returned=total / len(valid) if valid else None,
            same_genus=sum(int(v["score"]["same_genus"]) for v in valid),
            edit_roundtrips=sum(int(v["edit"]["passed"]) for v in valid),
            verified_openings_and_genus=sum(
                bool(
                    v["score"]["same_genus"]
                    and v["edit"]["passed"]
                    and not v["review"]["conflicting_views"]
                )
                for v in valid
            ),
            conflicts=sum(bool(v["review"]["conflicting_views"]) for v in valid),
            openings={
                key: sum(view[key] for v in valid for view in v["review"]["views"].values())
                for key in ("observed", "matched", "missed", "extra")
            },
        )
    paired = [r for r in rows if all(r[a]["score"] is not None for a in arms)]
    result["common_returns"] = len(paired)
    result["common_mean_iou"] = {
        a: sum(r[a]["score"]["iou"] for r in paired) / len(paired) if paired else None for a in arms
    }
    return result


def case(job):
    root, item, fields, output, arms = job
    weights = {}
    fp = item[1]
    folder = output / fp
    folder.mkdir()
    row = dict(mesh=fp)
    frames = []
    # Freeze all conversion decisions before opening the reference geometry.
    for arm, side in arms.items():
        source = fields / fp / "full" / (arm + ".npz")
        _, center, span, meta = organic37_capture.archive(source)
        check(meta["side"] == side and all(meta["available_xyz"]), "wrong condition")
        weights[arm] = meta["weights"]
        frames.append((center, span))
        decision = topology38.convert(source, folder / arm)
        check(decision["source"] == meta["source"], "changed field")
        row[arm] = dict(field=meta["source"], reason=decision.get("reason"), score=None)
    row["project"], tri = grid28.source(root, item)
    arrays = targets(tri)[1]
    frame = observations23.frame(arrays)[3:]
    check(all(np.allclose(f, frame, rtol=1e-6, atol=1e-7) for f in frames), "wrong registration")
    for arm in arms:
        path = folder / arm
        score = benchmark33.measure(tri, path)
        if score is not None:
            mesh = loft19_eval.triangles(repair29.reopen(path / "part.step"))
            row[arm].update(
                score=score,
                review=aperture39.compare(arrays, mesh),
                edit=organic37_benchmark.exercise(path),
            )
    organic16.write(folder / "score.json", row)
    return weights, row


def selected(names):
    if names is None:
        return ARMS.copy()
    check(
        names
        and len(set(names)) == len(names)
        and all(
            re.fullmatch("[a-z][a-z0-9_]{0,31}", k)
            and k
            not in {
                "mesh",
                "project",
                "weights",
                "attempts",
                "projects",
                "common_returns",
                "common_mean_iou",
            }
            for k in names
        ),
        "invalid or duplicate field names",
    )
    return {k: ARMS.get(k, 64) for k in names}


def run(roots, fields, output, workers=1, names=None):
    arms = selected(names)
    jobs = [(root, item) for root in roots for item in grid28.cohort(root)]
    check(jobs and len({item[1] for _, item in jobs}) == len(jobs), "empty or duplicate cohort")
    output.mkdir(parents=True, mode=0o700)
    check(type(workers) is int and 1 <= workers <= 8, "choose one to eight workers")
    tasks = [(root, item, fields, output, arms) for root, item in jobs]
    if workers == 1:
        results = list(map(case, tasks))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(case, tasks))
    weights = results[0][0]
    check(all(w == weights for w, _ in results), "mixed checkpoints")
    rows = [row for _, row in results]
    result = dict(weights=weights, **summarize(rows, arms))
    organic16.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    for arg in ("fields", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--names", nargs="+", help="Registered field names. Only coarse uses 32 cubed."
    )
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
