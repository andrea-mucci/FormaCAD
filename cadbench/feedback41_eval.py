"""Compare the frozen draft, matched learned corrections and bounded camera fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

from . import feedback41 as m, feedback41_fit as fit, joint30_train, shared39_compare
from .organic16_mesh import check


def models(dataset, study, seeds):
    manifest = m.data.manifest(dataset)
    hashes = dict(dataset=m.digest(dataset / "manifest.json"), editor=manifest["editor"])
    check(len(set(seeds)) == len(seeds) > 0, "invalid seeds")
    runs = {}
    epochs = set()
    for seed in seeds:
        runs[seed] = {}
        for arm in m.ARMS:
            path = study / f"{seed}-{arm}.pt"
            hashes[path.name] = m.digest(path)
            obj = torch.load(path, map_location="cpu", weights_only=True)
            check(
                obj["dataset"] == hashes["dataset"] and obj["seed"] == seed and obj["arm"] == arm,
                "mismatched run",
            )
            epochs.add(obj["epochs"])
            runs[seed][arm] = m.load(path, manifest["editor"])
    check(len(epochs) == 1, "different training budgets")
    return manifest, hashes, runs


def geometry(job):
    truth, guess = job
    return joint30_train.geometry([(None, truth)], [guess])


def score(dataset, study, seeds, output, workers):
    check(not output.exists() and 1 <= workers <= 8, "invalid output or workers")
    meta, hashes, runs = models(dataset, study, seeds)
    jobs = []
    for row in meta["test"]:
        obs, image = m.data.read(dataset, row)
        draft = row["draft"]
        estimates = [draft] + [
            m.correct(runs[s][k], draft, obs, image) for k in m.ARMS for s in seeds
        ]
        jobs.extend((m.organic28.design(row["index"]), r) for r in estimates)
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(geometry, jobs, chunksize=4))
    metrics = {}
    for key in scores[0]:
        if key == "shapes":
            continue
        a = np.array([r[key] for r in scores]).reshape(len(meta["test"]), -1).T
        parent = a[:1]
        direct, feedback = np.split(a[1:], 2)
        metrics[key] = dict(
            means=dict(
                parent=float(parent.mean()),
                direct=float(direct.mean()),
                feedback=float(feedback.mean()),
            ),
            minus_parent=shared39_compare.interval(feedback - parent),
            minus_direct=shared39_compare.interval(feedback - direct),
        )
    m.organic16.write(
        output,
        dict(
            **m.data.PRIVATE,
            inputs=hashes,
            designs=len(meta["test"]),
            seeds=seeds,
            order=["parent"] + [f"{k}-{s}" for k in m.ARMS for s in seeds],
            metrics=metrics,
            scores=scores,
        ),
    )


def inspect(job):
    from . import precision40

    dataset, row, output, editor, weights, noise = job
    torch.set_num_threads(1)
    obs, image = m.data.read(dataset, row)
    draft = row["draft"]
    if noise:
        rng = np.random.default_rng([41, row["index"], 1])
        obs["depth_mm"] = obs["depth_mm"] + rng.normal(0, noise, obs["mask"].shape) * obs["mask"]
        draft = m.data.predict(m.data.model(editor), obs)
        image = m.data.render(draft, obs)
    proposed = m.correct(m.load(weights, m.digest(editor)), draft, obs, image)
    control, control_trace = fit.refine(obs, draft, draft)
    refined, trace = fit.refine(obs, draft, proposed)
    # Finish selection before looking at reference dimensions.
    guesses = dict(parent=draft, feedback=proposed, fit_only=control, combined=refined)
    truth = m.organic28.design(row["index"])
    nominal = precision40.nominal(truth)
    path = output / str(row["index"])
    path.mkdir()
    with (path / "capture.npz").open("xb") as f:
        np.savez_compressed(f, **obs)
    scores = {}
    for key, r in guesses.items():
        folder = path / key
        try:
            m.export(r, folder)
            result = precision40.inspect_step(folder, nominal)
        except (RuntimeError, ValueError) as exc:
            result = dict(reason=str(exc), target=None, transfer=None)
        scores[key] = result
    result = dict(index=row["index"], fit_only=control_trace, combined=trace, scores=scores)
    m.organic16.write(path / "score.json", result)
    print(row["index"], flush=True)
    return result


def precision(dataset, study, seed, output, workers, editor, count, noise):
    from . import precision40

    meta, hashes, _ = models(dataset, study, [seed])
    check(
        1 <= count <= len(meta["test"])
        and 1 <= workers <= 8
        and 0 <= noise <= 1
        and m.digest(editor) == hashes["editor"],
        "invalid cohort, capture noise or editor",
    )
    output.mkdir(parents=True, mode=0o700)
    weights = study / f"{seed}-feedback.pt"
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                inspect,
                ((dataset, r, output, editor, weights, noise) for r in meta["test"][:count]),
            )
        )
    check(
        models(dataset, study, [seed])[1] == hashes and m.digest(editor) == hashes["editor"],
        "changed inputs",
    )
    summary = {
        arm: {
            kind: precision40.totals([r["scores"][arm][kind] for r in rows], precision40.BANDS)
            for kind in ("target", "transfer")
        }
        for arm in rows[0]["scores"]
    }
    m.organic16.write(
        output / "summary.json",
        dict(**m.data.PRIVATE, inputs=hashes, seed=seed, noise_mm=noise, summary=summary),
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for name, fn in (("score", score), ("precision", precision)):
        a = sub.add_parser(name)
        a.set_defaults(run=fn)
        for k in ("dataset", "study", "output"):
            a.add_argument("--" + k, type=Path, required=True)
        a.add_argument("--workers", type=int, default=2)
        if name == "score":
            a.add_argument("--seeds", type=int, nargs="+", default=[4101, 4102, 4103])
        else:
            a.add_argument("--editor", type=Path, required=True)
            a.add_argument("--seed", type=int, default=4101)
            a.add_argument("--count", type=int, default=12)
            a.add_argument("--noise", type=float, default=0.0)
    args = vars(p.parse_args())
    args.pop("run")(**args)
