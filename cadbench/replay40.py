"""Exercise generated STEP and confirmed edits on a fixed prefix of synthetic test cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import aperture39, joint37_data, multi29, organic16, organic28, revise38
from . import sections23, shared39, shared40, shared40_data
from .benchmark28 import digest
from .organic16_mesh import check


def capture(index, path):
    recipe = organic28.design(index)
    meta, arrays = organic28.sample(recipe)
    arrays.pop("triangles_mm")
    noisy = joint37_data.degraded(arrays, np.random.default_rng([38, index]))
    keep = ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
    with path.open("xb") as f:
        np.savez_compressed(f, **{k: noisy[k] for k in keep})
    return recipe, meta["normalized_sha256"]


def trial(generate, weights, source, truth, folder):
    # Always request a change. This is simulated confirmation on generated fixtures only.
    close = truth["through"] == truth["channels"]
    target = 0 if close else truth["channels"]
    request = multi29.SHIFT[int(close)]
    draft = folder / "draft"
    proposal = generate(weights, source, request, draft, step=True)
    shape = aperture39.repair29.reopen(draft / "part.step")
    state = proposal["recipe"]["channels"] == truth["channels"] and (
        proposal["recipe"]["through"] == sections23.genus(shape) == truth["through"]
    )
    views = aperture39.review(source, draft / "part.step")
    row = dict(state=state, aligned=not views["conflicting_views"], status="ask")
    if proposal["status"] == "proposal":
        result = revise38.revise(draft, folder / "edited", proposal["proposed_through"], step=True)
        count = result["step"]["through"]
        row.update(
            status="correct" if state and count == target else "wrong", through=count, target=target
        )
    return row


def case(job):
    i, item, models, output = job
    torch.set_num_threads(1)
    check(item["index"] == shared40_data.START["test"] + i, "wrong test order")
    folder = output / f"case-{i:03}"
    folder.mkdir()
    source = folder / "capture.npz"
    truth, key = capture(item["index"], source)
    check(key == item["key"], "wrong shape")
    row = {}
    for k, path in models.items():
        generate = shared39.generate if k == "parent" else shared40.generate
        try:
            row[k] = trial(generate, path, source, truth, folder / k)
        except (ValueError, RuntimeError) as exc:
            row[k] = dict(status="failed", reason=str(exc))
    organic16.write(folder / "score.json", row)
    print(i, row, flush=True)
    return row


def run(dataset, parent, compact, large, output, count, workers=1, wide=None):
    check(1 <= workers <= 8, "choose one to eight workers")
    manifest = dataset / "manifest.json"
    identity = digest(manifest)
    rows = json.loads(manifest.read_text())["test"]
    check(1 <= count <= len(rows), "choose a nonempty test prefix")
    if wide is None:
        check(compact is not None and large is not None, "supply both matched models")
        models = dict(parent=parent, compact=compact, large=large)
    else:
        check(compact is None and large is None, "wide replay runs separately")
        meta = torch.load(wide, map_location="cpu", weights_only=True)
        check(
            meta["size"] in shared40.WIDTHS
            and meta["size"].startswith("wide")
            and meta["hashes"]["parent"] == digest(parent),
            "wrong wider model",
        )
        models = {meta["size"]: wide}
    hashes = {k: digest(p) for k, p in models.items()}
    check(len(set(hashes.values())) == len(models), "duplicate weights")
    lineage = []
    for k in () if wide else ("compact", "large"):
        meta = torch.load(models[k], map_location="cpu", weights_only=True)
        check(
            meta["size"] == k and meta["hashes"]["parent"] == hashes["parent"],
            "wrong size or parent",
        )
        lineage.append((meta["hashes"], meta["seed"], meta["steps"]))
    check(not lineage or lineage[0] == lineage[1], "unpaired training runs")
    output.mkdir(parents=True, mode=0o700)
    jobs = [(i, item, models, output) for i, item in enumerate(rows[:count])]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(case, jobs))
    check(hashes == {k: digest(p) for k, p in models.items()}, "changed weights")
    check(digest(manifest) == identity, "changed test manifest")
    summary = {}
    for k in models:
        values = [r[k] for r in results]
        summary[k] = dict(
            attempts=count,
            **{
                s: sum(v["status"] == s for v in values)
                for s in ("correct", "wrong", "ask", "failed")
            },
            aligned_correct=sum(v["status"] == "correct" and v["aligned"] for v in values),
        )
    organic16.write(
        output / "summary.json",
        dict(
            private=True,
            weights=hashes,
            manifest=identity,
            summary=summary,
        ),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("compact", "large", "wide"):
        p.add_argument("--" + k, type=Path)
    for k in ("dataset", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=1)
    print(run(**vars(p.parse_args())))
