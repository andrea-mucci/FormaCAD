"""Measure cross-task transfer and the effect of removing or swapping spatial evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

from . import shared38_train as tr
from .organic16_mesh import check

q, v, f, s = tr.q, tr.v, tr.f, tr.s


def average(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def field_scores(logits, y):
    mask = logits.sigmoid().cpu().numpy() >= 0.5
    return dict(
        iou=float((mask & y).sum() / (mask | y).sum()),
        betti=tr.ft.signature(mask) == tr.ft.signature(y),
    )


def geometry(rows, estimates, workers):
    check(1 <= workers <= 8, "choose one to eight geometry workers")
    if workers == 1:
        return q.base.geometry(rows, estimates)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(
            pool.map(
                q.base.geometry,
                [rows[i::workers] for i in range(workers)],
                [estimates[i::workers] for i in range(workers)],
            )
        )
    count = sum(r["shapes"] for r in parts)
    return dict(
        shapes=count,
        **{k: sum(r[k] * r["shapes"] for r in parts) / count for k in parts[0] if k != "shapes"},
    )


@torch.inference_mode()
def evaluate(dataset, paired, field, editor, weights, output, workers=3):
    real, pairs = tr.inputs(dataset, paired, field, editor)
    meta = torch.load(weights, map_location="cpu", weights_only=True)
    for k, path in dict(
        dataset=dataset / "manifest.json",
        paired=paired / "manifest.json",
        field=field,
        editor=editor,
    ).items():
        check(meta[k] == tr.digest(path), "changed input")
    net = s.load(weights)
    old = f.load(field)
    parent = v.load(editor)[0][0]
    results = {}
    for group, rows in real.items():
        if group in ("train", "generated_train"):
            continue
        scores = {"parent": [], "shared": []}
        for row in rows:
            a = f.data.read(dataset / "cache", row)
            for mode in f.data.CONDITIONS:
                x = torch.from_numpy(f.data.view(a, mode))[None]
                for k, model in (("parent", old), ("shared", net.field)):
                    scores[k].append(field_scores(model(x)[0], a["truth"]))
        results[group] = {k: average(r) for k, r in scores.items()}
    tokens = []
    spatial = []
    recipes = []
    scores = {"parent": [], "shared": []}
    for row in pairs["test"]:
        a = f.data.read(paired, row)
        x = torch.from_numpy(a["x"])[None]
        grid, mixed = net.field(x, return_features=True)
        scores["shared"].append(field_scores(grid[0], a["truth"]))
        scores["parent"].append(field_scores(old(x)[0], a["truth"]))
        tokens.append(a["t"])
        spatial.append(mixed)
        recipes.append(v.data.organic28.design(row["index"]))
    results["fluted"] = {k: average(r) for k, r in scores.items()}
    t = torch.from_numpy(np.stack(tokens))
    z = torch.cat(spatial)
    for name, model, obs in (
        ("parent", parent, t),
        ("masked", net.editor, t),
        ("swapped", net.editor, net.connect(t, z.roll(1, 0))),
        ("shared", net.editor, net.connect(t, z)),
    ):
        rows = list(zip(obs.numpy(), recipes, strict=True))
        logits, actions, truth, estimates = q.base.infer(model, rows, q.TEST)
        n = len(truth) // len(rows)
        correct = wrong = asked = 0
        for i, (a, b, r) in enumerate(zip(logits.argmax(1), actions, truth, strict=True)):
            draft = estimates[i // n]
            value = q.base.truth(a, draft)
            if value == q.m.ASK:
                asked += 1
            elif value == q.base.truth(b, r) and all(
                draft[k] == r[k] for k in ("channels", "through")
            ):
                correct += 1
            else:
                wrong += 1
        results[name] = dict(
            geometry=geometry(rows, estimates, workers),
            intent=float((logits.argmax(1) == actions).float().mean()),
            correct=correct,
            wrong=wrong,
            asked=asked,
        )
        print(name, results[name], flush=True)
    check(not output.exists(), "choose a fresh report")
    q.tools34.save(output, dict(private=True, weights=tr.digest(weights), results=results))


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "field", "editor", "weights", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    evaluate(**vars(p.parse_args()))
