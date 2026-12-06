"""Compare identical initial observations, selective acquisition and always acquiring."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import view38 as v
from .organic16_mesh import check

q = v.q


def choose(test, request):
    return [
        b if flag else a for a, b, flag in zip(test["initial"], test["extra"], request, strict=True)
    ]


def evaluate(root, prior, models, output, seeds):
    check(len(set(seeds)) == len(seeds) > 0, "expected distinct seeds")
    test = v.data.read(root)["test"]
    output.mkdir(parents=True, exist_ok=False)
    report = []
    for seed in seeds:
        path = models / f"view-{seed}.pt"
        src = prior / f"joint-{seed}.pt"
        meta = torch.load(path, map_location="cpu", weights_only=True)
        check(
            meta["source"] == q.tools34.digest(src)
            and meta["seed"] == seed
            and all(
                q.tools34.digest(root / f"{k}.npz") == meta["data"][k]
                for k in ("train", "cal", "test")
            ),
            "lineage mismatch",
        )
        bundle, limit = v.load(path)
        x = np.stack([a for a, _ in test["initial"]])
        request = v.states(bundle[0], x).values.numpy() <= limit
        row = dict(seed=seed, threshold=limit, requested=int(request.sum()), designs=len(x))
        for name, model, rows in (
            ("prior", q.load(src), test["initial"]),
            ("initial", bundle, test["initial"]),
            ("selective", bundle, choose(test, request)),
            ("extra", bundle, test["extra"]),
        ):
            net, t, h = model
            pred = q.base.infer(net, rows, q.TEST)
            row[name] = dict(
                geometry=q.base.geometry(rows, pred[-1]), edits=q.e.estimated_state(pred, t, h)
            )
            print(seed, name, row[name], flush=True)
        # Exact expectation over uniform subsets of the same size, independent of scores.
        fraction = float(request.mean())
        row["uniform_expected"] = {
            k: (1 - fraction) * val + fraction * row["extra"]["geometry"][k]
            for k, val in row["initial"]["geometry"].items()
            if k != "shapes"
        }
        q.tools34.save(output / f"{seed}.json", row)
        report.append(row)
    q.tools34.save(output / "summary.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "models", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    evaluate(**vars(p.parse_args()))
