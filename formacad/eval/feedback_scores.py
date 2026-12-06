"""Paired tests of clean-depth and noisy-depth edits with identical unseen shapes."""

import formacad.eval.compare_late_fusion as compare_late_fusion_module
import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.measured_encoder as measured_encoder_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
import formacad.eval.metric_scores as metric_scores_module
import formacad.data.observation_cache as observation_cache_module
import formacad.eval.recipe_scores as recipe_scores_module
import formacad.data.shared_feedback_examples as shared_feedback_examples_module
import formacad.data.sources as sources_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

import formacad.models.train_feedback as train_feedback_module
from formacad.data.mesh_io import check

ARMS = ("parent", *feedback_encoder_module.ARMS)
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
    if isinstance(net, feedback_encoder_module.Shared):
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
    hashes = train_feedback_module.lineage(parent, cache, release)
    paths = dict(parent=parent, **{k: study / (k + ".pt") for k in feedback_encoder_module.ARMS})
    weights = {k: measured_encoder_module.digest(v) for k, v in paths.items()}
    schedules = set()
    for k in feedback_encoder_module.ARMS:
        a = torch.load(paths[k], weights_only=True, map_location="cpu")
        check(a["arm"] == k and a["hashes"] == hashes, "wrong checkpoint")
        schedules.add((a["seed"], a["steps"]))
    check(len(schedules) == 1, "mismatched training schedules")
    seed, steps = schedules.pop()
    parts = train_feedback_module.captures(cache, "test")
    real = observation_cache_module.read(release, "evaluation")
    info = metric_examples_module.read(release)["releases"]
    check(len(real["truth"]) == 6 * len(info["evaluation"]["rows"]), "missing real views")
    sections = dict(raw=metric_scores_module.sections(real["raw"], real["truth"]))
    scores = {k: {} for k in shared_feedback_examples_module.CONDITIONS}
    with ProcessPoolExecutor(workers) as pool:
        for arm, path in paths.items():
            net = (
                metric_encoder_module.load(path)
                if arm == "parent"
                else feedback_encoder_module.load(path)
            ).to(device)
            model = net if arm == "parent" else net.model
            # Real meshes provide section supervision only.
            maps = []
            for planes in real["planes"].split(48):
                maps.append(model.bridge(parts[0]["t"][:1].to(device), planes.to(device))[1].cpu())
            sections[arm] = metric_scores_module.sections(torch.cat(maps).sigmoid(), real["truth"])
            for condition, a in zip(shared_feedback_examples_module.CONDITIONS, parts, strict=True):
                counts = (3 * a["planes"][:, -2:, 0, 0]).round().long()
                predict, obs = adapter(net, a, device)
                metrics, details = recipe_scores_module.score(predict, obs, a["ids"], pool, counts)
                scores[condition][arm] = dict(metrics=metrics, rows=details)
                print(condition, arm, metrics, flush=True)
    check(
        weights == {k: measured_encoder_module.digest(v) for k, v in paths.items()},
        "changed checkpoint",
    )
    sources_module.write(
        output,
        dict(
            **feedback_encoder_module.PRIVATE,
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
    requests = len(train_channel_encoder_module.language(intent_encoder_module.LEGACY_REPLAY)[1])
    for r in reports:
        check(
            all(r.get(k) == v for k, v in feedback_encoder_module.PRIVATE.items())
            and all(r[k] == first[k] for k in ("ids", "indexes", "steps"))
            and r["hashes"]["dataset"] == first["hashes"]["dataset"],
            "unpaired reports",
        )
        for k in shared_feedback_examples_module.CONDITIONS:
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
    for k in shared_feedback_examples_module.CONDITIONS:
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
                minus_direct=compare_late_fusion_module.interval(
                    values["feedback"] - values["direct"]
                ),
                minus_parent=compare_late_fusion_module.interval(
                    values["feedback"] - values["parent"]
                ),
            )
    sections = {
        arm: {
            k: float(np.mean([r["sections"][arm][k] for r in reports]))
            for k in ("iou", "both_counts")
        }
        for arm in ("raw", *ARMS)
    }
    return dict(
        **feedback_encoder_module.PRIVATE,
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "train": "train_feedback_module",
        "m": "feedback_encoder_module",
        "s": "measured_encoder_module",
    },
)
