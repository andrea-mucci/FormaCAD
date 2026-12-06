"""Replay prior predictions and test transfer to independent STEP tessellations."""

import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.channel_step as channel_step_module
import formacad.data.feedback_examples as feedback_examples_module
import formacad.models.feedback as feedback_module
import formacad.data.fluted as fluted_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

import formacad.data.mesh_io as mesh_io_module
import formacad.data.intent_examples as intent_examples_module
import formacad.solvers.fluted_fit as fluted_fit_module
from formacad.data.mesh_io import check

START = 11300000


def perturb(obs, index, noise):
    rng = np.random.default_rng([42, index, 3])
    return dict(
        obs, depth_mm=obs["depth_mm"] + rng.normal(0, noise, obs["mask"].shape) * obs["mask"]
    )


def remesh(path, index, noise=0.1):
    import formacad.kernel.section_loft as section_loft_module
    import formacad.solvers.channel_repair as channel_repair_module

    tri = section_loft_module.tessellate(channel_repair_module.reopen(path))
    _, obs = mesh_io_module.targets(tri)
    return perturb(
        intent_examples_module.degraded(obs, np.random.default_rng([42, index, 2])), index, noise
    )


def ambiguity():
    """Two distinct interiors can produce exactly the same complete axial depth observations."""
    blind = dict(
        fluted_module.design(0), bend=0.37, bore_fraction=0.09, floor_fraction=0.15, through=0
    )
    open_ = dict(blind, through=1)
    _, a = fluted_module.sample(blind)
    b = feedback_examples_module.render(open_, a)
    check(
        all(np.array_equal(a[k], b[k]) for k in ("mask", "depth_mm")), "ambiguity fixture changed"
    )
    obs = dict(b, points_mm=np.empty((0, 3)), normals=np.empty((0, 3)))
    _, audit = fluted_fit_module.refine(obs, fluted_module.design(1))
    first, second = audit["candidates"][:2]
    check(
        bool(audit["questions"])
        and first["score"] == second["score"]
        and {first["recipe"]["through"], second["recipe"]["through"]} == {0, 1},
        "missed hidden topology",
    )
    return audit


def inspect(recipe, audit, target, folder):
    import formacad.solvers.metric_fit as metric_fit_module

    path = folder / "proposal"
    try:
        meta, _ = fluted_module.sample(recipe)
        path.mkdir()
        channel_step_module.export(recipe, meta, path / "part.step")
        sources_module.write(
            path / "record.json",
            dict(
                **feedback_examples_module.PRIVATE,
                origin="precision42",
                recipe=recipe,
                review_required=True,
            ),
        )
        score = metric_fit_module.inspect_step(path, target)
    except (RuntimeError, ValueError) as exc:
        score = dict(reason=str(exc), target=None, transfer=None)
    result = dict(asked=bool(audit["questions"]), scores=dict(fitted=score))
    sources_module.write(folder / "audit.json", audit)
    return result


def replay_case(job):
    """Read only archived proposals and observations until the new proposal is fixed."""
    import formacad.solvers.metric_fit as metric_fit_module

    dataset, prior, output, row, noise, editor, weights = job
    index = row["index"]
    folder = output / str(index)
    folder.mkdir()
    historical = prior / str(index)
    obs, _ = feedback_examples_module.read(dataset, row)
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
    draft = feedback_examples_module.predict(feedback_examples_module.model(editor), obs)
    pred = feedback_module.correct(
        feedback_module.load(weights, feedback_module.digest(editor)),
        draft,
        obs,
        feedback_examples_module.render(draft, obs),
    )
    for k, r in (("parent", draft), ("feedback", pred)):
        check(
            json.loads((historical / k / "record.json").read_text())["recipe"] == r,
            "changed prediction",
        )
    recipe, audit = fluted_fit_module.refine(obs, draft, pred)
    nominal = metric_fit_module.nominal(fluted_module.design(index))
    result = inspect(recipe, audit, nominal, folder)
    previous = json.loads((historical / "score.json").read_text())["scores"]
    for arm in ("combined", "fit_only"):
        score = metric_fit_module.inspect_step(historical / arm, nominal)
        check(score["hashes"] == previous[arm]["hashes"], "changed historical export")
        result["scores"][arm] = score
    sources_module.write(folder / "score.json", result)
    print(index, flush=True)
    return result


def transfer_case(job):
    import formacad.solvers.metric_fit as metric_fit_module

    output, index, editor, weights = job
    folder = output / str(index)
    folder.mkdir()
    nominal = fluted_module.design(index)
    path = folder / "reference.step"
    channel_step_module.build(nominal).exportStep(str(path))
    _, obs = fluted_module.sample(nominal)
    obs.pop("triangles_mm")
    faceted = perturb(
        intent_examples_module.degraded(obs, np.random.default_rng([42, index, 2])), index, 0.1
    )
    captures = dict(faceted=faceted, remeshed=remesh(path, index))
    result = {}
    for key, obs in captures.items():
        dest = folder / key
        dest.mkdir()
        with (dest / "capture.npz").open("xb") as f:
            np.savez_compressed(f, **obs)
        draft = feedback_examples_module.predict(feedback_examples_module.model(editor), obs)
        pred = feedback_module.correct(
            feedback_module.load(weights, feedback_module.digest(editor)),
            draft,
            obs,
            feedback_examples_module.render(draft, obs),
        )
        recipe, audit = fluted_fit_module.refine(obs, draft, pred)
        score = inspect(
            recipe, audit, metric_fit_module.measure(channel_repair_module.reopen(path)), dest
        )
        score.update(
            reference=feedback_module.digest(path),
            capture=feedback_module.digest(dest / "capture.npz"),
            draft=draft,
            prediction=pred,
        )
        sources_module.write(dest / "score.json", score)
        result[key] = score
    print(index, flush=True)
    return result


def totals(rows):
    import formacad.solvers.metric_fit as metric_fit_module

    out = {}
    for arm in rows[0]["scores"]:
        out[arm] = {
            kind: metric_fit_module.totals(
                [r["scores"][arm][kind] for r in rows], metric_fit_module.BANDS
            )
            for kind in ("target", "transfer")
        }
    unflagged = [r["scores"]["fitted"]["target"] for r in rows if not r["asked"]]
    return dict(
        scores=out,
        asked=len(rows) - len(unflagged),
        unflagged=metric_fit_module.totals(unflagged, metric_fit_module.BANDS),
    )


def run(output, editor, weights, count, workers, dataset=None, prior=None):
    check(1 <= workers <= 8 and 1 <= count <= 96, "invalid study size")
    check((dataset is None) == (prior is None), "supply dataset and replay together")
    paths = dict(editor=editor, weights=weights)
    if dataset:
        paths.update(dataset=dataset / "manifest.json", prior=prior / "summary.json")
    before = {k: feedback_module.digest(p) for k, p in paths.items()}
    check(
        feedback_module.load(weights, before["editor"])[0] == "feedback",
        "need matched feedback checkpoint",
    )
    output.mkdir(mode=0o700, parents=True)
    report = dict(**feedback_examples_module.PRIVATE, inputs=before, count=count)
    with ProcessPoolExecutor(workers) as pool:
        if dataset:
            meta = feedback_examples_module.manifest(dataset)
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
    check(before == {k: feedback_module.digest(p) for k, p in paths.items()}, "changed inputs")
    sources_module.write(output / "summary.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("output", "editor", "weights", "dataset", "prior"):
        parser.add_argument("--" + k, type=Path, required=k not in ("dataset", "prior"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "organic16_mesh": "mesh_io_module",
        "joint37_data": "intent_examples_module",
        "core": "fluted_fit_module",
        "m": "feedback_module",
    },
)
