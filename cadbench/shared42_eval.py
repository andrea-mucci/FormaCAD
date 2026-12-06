"""Paired tests of clean-depth and noisy-depth edits with identical unseen shapes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import shared42_train as train
from .organic16_mesh import check

m, s = train.m, train.s
ARMS = ("parent", *m.ARMS)
METRICS = (
    "iou48",
    "channel_state_accuracy",
    "lobe_accuracy",
    "radius_mae_mm",
    "height_mae_mm",
    "wrong",
    "guarded_wrong",
    "guarded_missed_edit",
    "guarded_correct",
)
COUNTS = METRICS[5:]


def adapter(net, a, device):
    t, planes, x = (a[k].to(device) for k in ("t", "planes", "features"))
    if isinstance(net, m.Shared):
        obs = net.condition(t, planes, x)[0]
        # The historical evaluator repeats each geometry row for every request.
        # Carry the proposal dimensions alongside it and strip them before attention.
        row = torch.zeros_like(obs[:, :1])
        row[:, 0, :9] = x[:, :9]
        obs = torch.cat((obs, row), 1)

        def predict(u, w):
            return tuple(
                y.cpu()
                for y in net.edit(u[:, :-1].to(device), w.to(device), u[:, -1, :9].to(device))
            )
    else:
        obs = net.bridge(t, planes)[0]

        def predict(u, w):
            return tuple(y.cpu() for y in net.editor(u.to(device), w.to(device)))

    return predict, obs.cpu()


@torch.inference_mode()
def score(parent, cache, release, study, output, workers, device):
    check(1 <= workers <= 8 and not output.exists(), "bad workers or output")
    hashes = train.lineage(parent, cache, release)
    paths = dict(parent=parent, **{k: study / (k + ".pt") for k in m.ARMS})
    weights = {k: s.digest(v) for k, v in paths.items()}
    schedules = set()
    for k in m.ARMS:
        a = torch.load(paths[k], weights_only=True, map_location="cpu")
        check(a["arm"] == k and a["hashes"] == hashes, "wrong checkpoint")
        schedules.add((a["seed"], a["steps"]))
    check(len(schedules) == 1, "mismatched training schedules")
    seed, steps = schedules.pop()
    parts = train.captures(cache, "test")
    real = s.c.read(release, "evaluation")
    info = s.data.read(release)["releases"]
    check(len(real["truth"]) == 6 * len(info["evaluation"]["rows"]), "missing real views")
    sections = dict(raw=s.ev.sections(real["raw"], real["truth"]))
    scores = {k: {} for k in m.data.CONDITIONS}
    with ProcessPoolExecutor(workers) as pool:
        for arm, path in paths.items():
            net = (s.m.load(path) if arm == "parent" else m.load(path)).to(device)
            model = net if arm == "parent" else net.model
            # Real meshes provide section supervision only.
            maps = []
            for planes in real["planes"].split(48):
                maps.append(model.bridge(parts[0]["t"][:1].to(device), planes.to(device))[1].cpu())
            sections[arm] = s.ev.sections(torch.cat(maps).sigmoid(), real["truth"])
            for condition, a in zip(m.data.CONDITIONS, parts, strict=True):
                counts = (3 * a["planes"][:, -2:, 0, 0]).round().long()
                predict, obs = adapter(net, a, device)
                metrics, details = s.ev.ev.score(predict, obs, a["ids"], pool, counts)
                scores[condition][arm] = dict(metrics=metrics, rows=details)
                print(condition, arm, metrics, flush=True)
    check(weights == {k: s.digest(v) for k, v in paths.items()}, "changed checkpoint")
    m.f.organic16.write(
        output,
        dict(
            **m.PRIVATE,
            hashes=hashes,
            weights=weights,
            seed=seed,
            steps=steps,
            ids=parts[0]["ids"],
            indexes={k: v["indexes"] for k, v in info.items()},
            sections=sections,
            scores=scores,
        ),
    )


def compare(reports):
    check(
        len(reports) >= 2
        and len({r["seed"] for r in reports}) == len(reports)
        and len({r["weights"]["parent"] for r in reports}) == len(reports),
        "need independent fits",
    )
    first = reports[0]
    ids = first["ids"]
    check(ids and len(set(ids)) == len(ids), "invalid designs")
    requests = len(m.q.base.language(m.q.TEST)[1])
    for r in reports:
        check(
            all(r.get(k) == v for k, v in m.PRIVATE.items())
            and all(r[k] == first[k] for k in ("ids", "indexes", "steps"))
            and r["hashes"]["dataset"] == first["hashes"]["dataset"],
            "unpaired reports",
        )
        for k in m.data.CONDITIONS:
            for arm in ARMS:
                rows = r["scores"][k][arm]["rows"]
                check(len(rows) == len(ids), "missing shapes")
                for row in rows:
                    for prefix in ("", "guarded_"):
                        n = [
                            row.get(prefix + v, 0)
                            for v in ("correct", "wrong", "correct_question", "missed_edit")
                        ]
                        check(
                            all(type(v) is int and v >= 0 for v in n) and sum(n) == requests,
                            "incomplete requests",
                        )
    metrics = {}
    for k in m.data.CONDITIONS:
        metrics[k] = {}
        for name in METRICS:
            values = {}
            for arm in ARMS:
                x = np.asarray(
                    [
                        [
                            row.get(name, 0) if name in COUNTS else row[name]
                            for row in r["scores"][k][arm]["rows"]
                        ]
                        for r in reports
                    ],
                    float,
                )
                check(x.shape == (len(reports), len(ids)) and np.isfinite(x).all(), "bad scores")
                values[arm] = x
            metrics[k][name] = dict(
                means={a: float(x.mean()) for a, x in values.items()},
                minus_direct=s.ev.stats.interval(values["feedback"] - values["direct"]),
                minus_parent=s.ev.stats.interval(values["feedback"] - values["parent"]),
            )
    sections = {
        arm: {
            k: float(np.mean([r["sections"][arm][k] for r in reports]))
            for k in ("iou", "both_counts")
        }
        for arm in ("raw", *ARMS)
    }
    return dict(
        **m.PRIVATE,
        seeds=len(reports),
        designs=len(ids),
        requests_per_design=requests,
        metrics=metrics,
        sections=sections,
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("score")
    for k in "parent cache release study output".split():
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = sub.add_parser("compare")
    a.add_argument("reports", type=Path, nargs="+")
    a.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    if args.pop("mode") == "score":
        score(**args)
    else:
        report = compare([json.loads(p.read_text()) for p in args["reports"]])
        with args["output"].open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
