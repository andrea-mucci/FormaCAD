"""Replay prior predictions and test transfer to independent STEP tessellations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from . import organic16_mesh, joint37_data, precision42 as core
from .organic16_mesh import check

m = core.m
START = 11300000


def perturb(obs, index, noise):
    rng = np.random.default_rng([42, index, 3])
    return dict(
        obs, depth_mm=obs["depth_mm"] + rng.normal(0, noise, obs["mask"].shape) * obs["mask"]
    )


def remesh(path, index, noise=0.1):
    from . import loft26, repair29

    tri = loft26.tessellate(repair29.reopen(path))
    _, obs = organic16_mesh.targets(tri)
    return perturb(joint37_data.degraded(obs, np.random.default_rng([42, index, 2])), index, noise)


def ambiguity():
    """Two distinct interiors can produce exactly the same complete axial depth observations."""
    blind = dict(
        m.organic28.design(0), bend=0.37, bore_fraction=0.09, floor_fraction=0.15, through=0
    )
    open_ = dict(blind, through=1)
    _, a = m.organic28.sample(blind)
    b = m.data.render(open_, a)
    check(
        all(np.array_equal(a[k], b[k]) for k in ("mask", "depth_mm")), "ambiguity fixture changed"
    )
    obs = dict(b, points_mm=np.empty((0, 3)), normals=np.empty((0, 3)))
    _, audit = core.refine(obs, m.organic28.design(1))
    first, second = audit["candidates"][:2]
    check(
        bool(audit["questions"])
        and first["score"] == second["score"]
        and {first["recipe"]["through"], second["recipe"]["through"]} == {0, 1},
        "missed hidden topology",
    )
    return audit


def inspect(recipe, audit, target, folder):
    from . import precision40 as p

    path = folder / "proposal"
    try:
        meta, _ = m.organic28.sample(recipe)
        path.mkdir()
        p.multi29_step.export(recipe, meta, path / "part.step")
        m.organic16.write(
            path / "record.json",
            dict(**m.data.PRIVATE, origin="precision42", recipe=recipe, review_required=True),
        )
        score = p.inspect_step(path, target)
    except (RuntimeError, ValueError) as exc:
        score = dict(reason=str(exc), target=None, transfer=None)
    result = dict(asked=bool(audit["questions"]), scores=dict(fitted=score))
    m.organic16.write(folder / "audit.json", audit)
    return result


def replay_case(job):
    """Read only archived proposals and observations until the new proposal is fixed."""
    from . import precision40 as p

    dataset, prior, output, row, noise, editor, weights = job
    index = row["index"]
    folder = output / str(index)
    folder.mkdir()
    historical = prior / str(index)
    obs, _ = m.data.read(dataset, row)
    if noise:
        rng = np.random.default_rng([41, index, 1])
        obs = dict(
            obs, depth_mm=obs["depth_mm"] + rng.normal(0, noise, obs["mask"].shape) * obs["mask"]
        )
    with np.load(historical / "capture.npz", allow_pickle=False) as f:
        check(
            set(f.files) == set(obs) and all(np.array_equal(f[k], obs[k]) for k in obs),
            "changed capture",
        )
    draft = m.data.predict(m.data.model(editor), obs)
    pred = m.correct(m.load(weights, m.digest(editor)), draft, obs, m.data.render(draft, obs))
    for k, r in (("parent", draft), ("feedback", pred)):
        check(
            json.loads((historical / k / "record.json").read_text())["recipe"] == r,
            "changed prediction",
        )
    recipe, audit = core.refine(obs, draft, pred)
    nominal = p.nominal(m.organic28.design(index))
    result = inspect(recipe, audit, nominal, folder)
    previous = json.loads((historical / "score.json").read_text())["scores"]
    for arm in ("combined", "fit_only"):
        score = p.inspect_step(historical / arm, nominal)
        check(score["hashes"] == previous[arm]["hashes"], "changed historical export")
        result["scores"][arm] = score
    m.organic16.write(folder / "score.json", result)
    print(index, flush=True)
    return result


def transfer_case(job):
    from . import precision40 as p

    output, index, editor, weights = job
    folder = output / str(index)
    folder.mkdir()
    nominal = m.organic28.design(index)
    path = folder / "reference.step"
    p.multi29_step.build(nominal).exportStep(str(path))
    _, obs = m.organic28.sample(nominal)
    obs.pop("triangles_mm")
    faceted = perturb(joint37_data.degraded(obs, np.random.default_rng([42, index, 2])), index, 0.1)
    captures = dict(faceted=faceted, remeshed=remesh(path, index))
    result = {}
    for key, obs in captures.items():
        dest = folder / key
        dest.mkdir()
        with (dest / "capture.npz").open("xb") as f:
            np.savez_compressed(f, **obs)
        draft = m.data.predict(m.data.model(editor), obs)
        pred = m.correct(m.load(weights, m.digest(editor)), draft, obs, m.data.render(draft, obs))
        recipe, audit = core.refine(obs, draft, pred)
        score = inspect(recipe, audit, p.measure(p.repair29.reopen(path)), dest)
        score.update(
            reference=m.digest(path),
            capture=m.digest(dest / "capture.npz"),
            draft=draft,
            prediction=pred,
        )
        m.organic16.write(dest / "score.json", score)
        result[key] = score
    print(index, flush=True)
    return result


def totals(rows):
    from . import precision40 as p

    out = {}
    for arm in rows[0]["scores"]:
        out[arm] = {
            kind: p.totals([r["scores"][arm][kind] for r in rows], p.BANDS)
            for kind in ("target", "transfer")
        }
    unflagged = [r["scores"]["fitted"]["target"] for r in rows if not r["asked"]]
    return dict(
        scores=out, asked=len(rows) - len(unflagged), unflagged=p.totals(unflagged, p.BANDS)
    )


def run(output, editor, weights, count, workers, dataset=None, prior=None):
    check(1 <= workers <= 8 and 1 <= count <= 96, "invalid study size")
    check((dataset is None) == (prior is None), "supply dataset and replay together")
    paths = dict(editor=editor, weights=weights)
    if dataset:
        paths.update(dataset=dataset / "manifest.json", prior=prior / "summary.json")
    before = {k: m.digest(p) for k, p in paths.items()}
    check(m.load(weights, before["editor"])[0] == "feedback", "need matched feedback checkpoint")
    output.mkdir(mode=0o700, parents=True)
    report = dict(**m.data.PRIVATE, inputs=before, count=count)
    with ProcessPoolExecutor(workers) as pool:
        if dataset:
            meta = m.data.manifest(dataset)
            old = json.loads(paths["prior"].read_text())
            inputs = old["inputs"]
            check(
                len(meta["test"]) >= count
                and old["private"] is True
                and inputs["editor"] == before["editor"] == meta["editor"]
                and inputs["dataset"] == before["dataset"]
                and inputs[f"{old['seed']}-feedback.pt"] == before["weights"],
                "mismatched replay",
            )
            noise = old["noise_mm"]
            rows = list(
                pool.map(
                    replay_case,
                    (
                        (dataset, prior, output, r, noise, editor, weights)
                        for r in meta["test"][:count]
                    ),
                )
            )
            report.update(noise_mm=noise, retrospective=True, summary=totals(rows))
        else:
            rows = list(
                pool.map(
                    transfer_case,
                    ((output, i, editor, weights) for i in range(START, START + count)),
                )
            )
            report.update(
                noise_mm=0.1,
                start=START,
                summary={k: totals([row[k] for row in rows]) for k in rows[0]},
            )
    check(before == {k: m.digest(p) for k, p in paths.items()}, "changed inputs")
    m.organic16.write(output / "summary.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("output", "editor", "weights", "dataset", "prior"):
        parser.add_argument("--" + k, type=Path, required=k not in ("dataset", "prior"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
