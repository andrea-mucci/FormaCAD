"""Inspect reopened STEP drafts from matched shared editors on the first held-out designs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import torch

from . import precision40 as audit, shared41 as s
from .organic16_mesh import check


def measure(job):
    folder, index, candidates = job
    target = audit.nominal(audit.organic28.design(index))
    folder.mkdir()
    results = {}
    for name, recipe in candidates.items():
        step = folder / (name + ".step")
        try:
            meta, _ = audit.organic28.sample(recipe)
            audit.multi29_step.export(recipe, meta, step)
            actual = audit.measure(audit.repair29.reopen(step))
            results[name] = dict(step=s.digest(step), result=audit.compare(target, actual))
        except (ValueError, RuntimeError) as exc:
            results[name] = dict(result=None, error=str(exc))
    return dict(index=index, results=results)


@torch.inference_mode()
def run(cache, parent, study, output, count, workers):
    meta = s.data.read(cache)
    hashes = dict(meta["hashes"], cache=s.digest(cache / "manifest.json"))
    check(s.digest(parent) == hashes["parent"], "wrong parent")
    test = s.c.read(cache, "test")
    check(1 <= count <= len(test["ids"]) and 1 <= workers <= 8, "invalid count or workers")
    ids = test["ids"][:count]
    check(ids == list(range(s.START["test"], s.START["test"] + count)), "wrong test order")
    paths = dict(parent=parent, **{k: study / (k + ".pt") for k in s.ARMS})
    weights = {k: s.digest(p) for k, p in paths.items()}
    predictions = [{} for _ in ids]
    schedules = set()
    for name, path in paths.items():
        if name != "parent":
            obj = torch.load(path, map_location="cpu", weights_only=True)
            check(
                obj["generation"] == 41 and obj["hashes"] == hashes and obj["arm"] == name,
                "wrong fit",
            )
            schedules.add((obj["seed"], obj["steps"]))
        net = s.m.load(path)
        obs = net.bridge(test["t"][:count], test["planes"][:count])[0]
        # Same first prompt and pre-edit reconstruction as the full scoring pass.
        rows = [(v, None) for v in obs.numpy()]
        estimates = s.m.q.base.infer(net.editor, rows, s.m.q.TEST)[-1]
        for row, recipe in zip(predictions, estimates, strict=True):
            row[name] = recipe
    check(
        len(schedules) == 1 and weights == {k: s.digest(p) for k, p in paths.items()},
        "changed fits",
    )
    output.mkdir(parents=True)
    jobs = [(output / str(i), i, r) for i, r in zip(ids, predictions, strict=True)]
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(measure, jobs))
    summary = {
        k: audit.totals([row["results"][k]["result"] for row in records], audit.BANDS)
        for k in paths
    }
    s.m.q.tools34.save(
        output / "summary.json",
        dict(private=True, hashes=hashes, weights=weights, summary=summary, rows=records),
    )
    return {k: v["passed"] for k, v in summary.items()}


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "parent", "study", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    print(run(**vars(parser.parse_args())))
