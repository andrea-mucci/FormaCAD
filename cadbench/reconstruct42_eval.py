"""Paired end-to-end STEP audit on a separate procedural series, including held proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import torch

from . import reconstruct42 as r
from .organic16_mesh import check

c = r.c
START = 12300000
ARMS = ("direct", "feedback")
STAGES = ("raw", "fit")


@lru_cache(maxsize=2)
def model(path):
    torch.set_num_threads(1)
    return r.s.load(path)


def proposals(net, obs):
    from . import precision42

    neural = r.s.infer(net, obs)[0]
    yield "raw", neural["recipe"], None
    recipe, fit = precision42.refine(obs, neural["recipe"])
    yield "fit", recipe, r.questions(recipe, neural, fit)


def score(geometry, nominal, links, pending):
    result = c.audit.compare(nominal, geometry["measured"])
    paired = {
        str(t): c.decide(geometry["channels"], c.reference(links, t))["status"]
        for t in c.audit.BANDS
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
    nominal_shape = c.audit.multi29_step.build(c.audit.organic28.design(index))
    nominal = c.audit.measure(nominal_shape)
    links = c.links(nominal_shape, nominal)
    rows = {}
    for condition in ("clean", "noisy"):
        obs = r.s.capture(index, noisy=condition == "noisy")
        rows[condition] = {}
        for arm, path in weights.items():
            net = model(path)
            check(net.arm == arm, "wrong checkpoint arm")
            results = rows[condition][arm] = {}
            try:
                for stage, recipe, pending in proposals(net, obs):
                    dest = folder / f"{condition}-{arm}-{stage}.step"
                    try:
                        geometry = r.export(recipe, dest)
                        results[stage] = dict(
                            recipe=recipe, **score(geometry, nominal, links, pending)
                        )
                    except (ValueError, RuntimeError) as exc:
                        results[stage] = dict(error=str(exc))
            except (ValueError, RuntimeError) as exc:
                for stage in STAGES:
                    results.setdefault(stage, dict(error=str(exc)))
    c.organic16.write(folder / "score.json", rows)
    print(index, flush=True)
    return rows


def aggregate(rows):
    result = c.audit.totals([x.get("result") for x in rows], c.audit.BANDS)
    ready = [x for x in rows if x.get("transfer") and x.get("questions") == []]

    def passed(x, t):
        return bool(
            x.get("transfer")
            and c.audit.passes(x["result"], t)
            and x["paired"][str(t)] == "within_limits"
        )

    result.update(
        transferred=sum(bool(x.get("transfer")) for x in rows),
        joint={str(t): sum(passed(x, t) for x in rows) for t in c.audit.BANDS},
        review_without_questions=len(ready)
        if any(x.get("questions") is not None for x in rows)
        else None,
        review_joint={str(t): sum(passed(x, t) for x in ready) for t in c.audit.BANDS},
    )
    return result


def run(study, output, count, workers):
    check(1 <= count <= 256 and 1 <= workers <= 8, "invalid study size")
    paths = {k: study / (k + ".pt") for k in ARMS}
    before = {k: c.digest(p) for k, p in paths.items()}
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
    check(before == {k: c.digest(p) for k, p in paths.items()}, "changed checkpoints")
    summary = {
        condition: {
            arm: {stage: aggregate([x[condition][arm][stage] for x in rows]) for stage in STAGES}
            for arm in ARMS
        }
        for condition in ("clean", "noisy")
    }
    c.organic16.write(
        output / "summary.json",
        dict(**r.s.PRIVATE, weights=before, start=START, count=count, summary=summary),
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
