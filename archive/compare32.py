"""Isolate the effect of learned plane votes using fixed upstream proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import torch
from . import benchmark32, generate32, grid28, organic16 as o, segment31
from .benchmark28 import digest
from .generate28 import read
from .organic16_mesh import check, targets
from .region32_eval import summary


def predict(job):
    root, baseline, weights, output, i, item, key = job
    torch.set_num_threads(1)
    model = segment31.load(weights, root=root) if key == "learned" else None
    name = f"case-{i:03}"
    _, tri = grid28.source(root, item)
    dest = output / name / key
    result = generate32.select(targets(tri)[1], baseline / name / "prior", dest, model)
    if result["candidate"] not in (None, "prior"):
        benchmark32.exercise(dest)


def evaluate(root, baseline, weights, output):
    rows = []
    for i, item in enumerate(grid28.cohort(root)):
        project, tri = grid28.source(root, item)
        name = f"case-{i:03}"
        saved = read(baseline / name / "score.json")
        check(saved["project"] == project, "wrong project")
        recipes = []
        scores = []
        cache = {}
        for key in ("geometry", "learned"):
            dest = output / name / key
            result = read(dest / "decision.json")
            check(result["learned_planes"] == (key == "learned"), "wrong plane mode")
            if result["candidate"]:
                recipes.append(read(dest / "recipe.json"))
                # Identical STEP bytes have the same score within this project.
                fingerprint = digest(dest / "part.step")
                if fingerprint not in cache:
                    cache[fingerprint] = benchmark32.score(tri, dest)
                scores.append(cache[fingerprint])
            else:
                recipes.append(None)
                scores.append(None)
        check(scores[0] == saved["after"], "geometry replay changed")
        rows.append(
            dict(
                project=project,
                geometry=scores[0],
                learned=scores[1],
                changed=recipes[0] != recipes[1],
            )
        )
    report = {k: summary([r[k] for r in rows]) for k in ("geometry", "learned")}
    report.update(changed_recipes=sum(r["changed"] for r in rows), checkpoint=digest(weights))
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", report)
    return report


def run(root, baseline, weights, output, workers=1):
    manifest = read(baseline / "manifest.json")
    check(
        manifest["mode"] == "fresh" and manifest["index"] == digest(root / "bounded/index.jsonl"),
        "wrong baseline",
    )
    check(1 <= workers <= 8, "choose one to eight workers")
    segment31.load(weights, root=root)
    jobs = [
        (root, baseline, weights, output, i, item, key)
        for i, item in enumerate(grid28.cohort(root))
        for key in ("geometry", "learned")
    ]

    # Start expensive boundary representations early to reduce idle workers.
    def size(job):
        path = baseline / f"case-{job[4]:03}" / "prior/part.step"
        return path.stat().st_size if path.exists() else 0

    jobs.sort(key=size, reverse=True)
    output.mkdir(parents=True)
    if workers == 1:
        for job in jobs:
            predict(job)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(predict, jobs))
    return evaluate(root, baseline, weights, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
