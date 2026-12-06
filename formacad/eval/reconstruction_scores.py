"""Paired end-to-end STEP audit on a separate procedural series, including held proposals."""

import formacad.kernel.channel_step as channel_step_module
import formacad.inspect.connections as connections_module
import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.data.fluted as fluted_module
import formacad.solvers.metric_fit as metric_fit_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import torch

import formacad.solvers.reconstruction as reconstruction_module
from formacad.data.mesh_io import check

START = 12300000
ARMS = ("direct", "feedback")
STAGES = ("raw", "fit")


@lru_cache(maxsize=2)
def model(path):
    torch.set_num_threads(1)
    return feedback_encoder_module.load(path)


def proposals(net, obs):
    import formacad.solvers.fluted_fit as fluted_fit_module

    neural = feedback_encoder_module.infer(net, obs)[0]
    yield "raw", neural["recipe"], None
    recipe, fit = fluted_fit_module.refine(obs, neural["recipe"])
    yield "fit", recipe, reconstruction_module.questions(recipe, neural, fit)


def score(geometry, nominal, links, pending):
    result = metric_fit_module.compare(nominal, geometry["measured"])
    paired = {
        str(t): connections_module.decide(
            geometry["channels"], connections_module.reference(links, t)
        )["status"]
        for t in metric_fit_module.BANDS
    }
    return dict(
        result=result,
        paired=paired,
        transfer=geometry["transfer_ok"],
        questions=pending,
        step=geometry["step"],
    )


def one(job):
    folder, index, weights = job
    folder.mkdir()
    nominal_shape = channel_step_module.build(fluted_module.design(index))
    nominal = metric_fit_module.measure(nominal_shape)
    links = connections_module.links(nominal_shape, nominal)
    rows = {}
    for condition in ("clean", "noisy"):
        obs = feedback_encoder_module.capture(index, noisy=condition == "noisy")
        rows[condition] = {}
        for arm, path in weights.items():
            net = model(path)
            check(net.arm == arm, "wrong checkpoint arm")
            results = rows[condition][arm] = {}
            try:
                for stage, recipe, pending in proposals(net, obs):
                    dest = folder / f"{condition}-{arm}-{stage}.step"
                    try:
                        geometry = reconstruction_module.export(recipe, dest)
                        results[stage] = dict(
                            recipe=recipe, **score(geometry, nominal, links, pending)
                        )
                    except (ValueError, RuntimeError) as exc:
                        results[stage] = dict(error=str(exc))
            except (ValueError, RuntimeError) as exc:
                for stage in STAGES:
                    results.setdefault(stage, dict(error=str(exc)))
    sources_module.write(folder / "score.json", rows)
    print(index, flush=True)
    return rows


def aggregate(rows):
    result = metric_fit_module.totals([x.get("result") for x in rows], metric_fit_module.BANDS)
    ready = [x for x in rows if x.get("transfer") and x.get("questions") == []]

    def passed(x, t):
        return bool(
            x.get("transfer")
            and metric_fit_module.passes(x["result"], t)
            and x["paired"][str(t)] == "within_limits"
        )

    result.update(
        transferred=sum(bool(x.get("transfer")) for x in rows),
        joint={str(t): sum(passed(x, t) for x in rows) for t in metric_fit_module.BANDS},
        review_without_questions=len(ready)
        if any(x.get("questions") is not None for x in rows)
        else None,
        review_joint={str(t): sum(passed(x, t) for x in ready) for t in metric_fit_module.BANDS},
    )
    return result


def run(study, output, count, workers):
    check(1 <= count <= 256 and 1 <= workers <= 8, "invalid study size")
    paths = {k: study / (k + ".pt") for k in ARMS}
    before = {k: connections_module.digest(p) for k, p in paths.items()}
    lineage = []
    for arm, path in paths.items():
        obj = torch.load(path, map_location="cpu", weights_only=True)
        check(obj["arm"] == arm, "wrong checkpoint arm")
        lineage.append((obj["seed"], obj["steps"], obj["hashes"]))
    check(lineage[0] == lineage[1], "unmatched studies")
    output.mkdir(parents=True, mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(one, ((output / str(i), i, paths) for i in range(START, START + count)))
        )
    check(
        before == {k: connections_module.digest(p) for k, p in paths.items()}, "changed checkpoints"
    )
    summary = {
        condition: {
            arm: {stage: aggregate([x[condition][arm][stage] for x in rows]) for stage in STAGES}
            for arm in ARMS
        }
        for condition in ("clean", "noisy")
    }
    sources_module.write(
        output / "summary.json",
        dict(
            **feedback_encoder_module.PRIVATE,
            weights=before,
            start=START,
            count=count,
            summary=summary,
        ),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=2)
    print(run(**vars(p.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"r": "reconstruction_module", "c": "connections_module"}
)
