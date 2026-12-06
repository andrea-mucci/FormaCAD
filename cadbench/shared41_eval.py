"""Compare Gen-41 continuation, new data and physical supervision on identical held-out designs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import shared41 as s
from .organic16_mesh import check


@torch.inference_mode()
def score(cache, parent, study, output, workers, device):
    check(not output.exists() and 1 <= workers <= 8, "bad output or workers")
    meta = s.data.read(cache)
    hashes = dict(meta["hashes"], cache=s.digest(cache / "manifest.json"))
    check(s.digest(parent) == hashes["parent"], "wrong parent")
    paths = dict(parent=parent, **{k: study / (k + ".pt") for k in s.ARMS})
    weights = {k: s.digest(p) for k, p in paths.items()}
    runs = []
    for k in s.ARMS:
        a = torch.load(paths[k], map_location="cpu", weights_only=True)
        check(a["generation"] == 41 and a["arm"] == k and a["hashes"] == hashes, "wrong checkpoint")
        runs.append((a["seed"], a["steps"]))
    check(len(set(runs)) == 1, "mismatched runs")
    test = s.c.read(cache, "test")
    real = s.c.read(cache, "evaluation")
    check(
        len(real["truth"]) == 6 * len(meta["releases"]["evaluation"]["rows"]), "wrong capture count"
    )
    counts = (3 * test["planes"][:, -2:, 0, 0]).round().long()
    details = {}
    metrics = {}
    sections = {"raw": s.ev.sections(real["raw"], real["truth"])}
    with ProcessPoolExecutor(workers) as pool:
        for name, path in paths.items():
            net = s.m.load(path)
            _, maps, _ = net.bridge(test["t"][:1], real["planes"])
            sections[name] = s.ev.sections(maps.sigmoid(), real["truth"])
            obs = net.bridge(test["t"], test["planes"])[0]
            net.editor.to(device)

            def predict(x, w, editor=net.editor):
                return tuple(t.cpu() for t in editor(x.to(device), w.to(device)))

            metrics[name], details[name] = s.ev.ev.score(predict, obs, test["ids"], pool, counts)
            print(name, metrics[name], flush=True)
    check(weights == {k: s.digest(p) for k, p in paths.items()}, "changed checkpoint")
    s.m.q.tools34.save(
        output,
        dict(
            private=True,
            weights=weights,
            seed=runs[0][0],
            steps=runs[0][1],
            dataset=meta["new"],
            indexes={k: v["indexes"] for k, v in meta["releases"].items()},
            ids=test["ids"],
            metrics=metrics,
            sections=sections,
            details=details,
        ),
    )


def compare(reports):
    check(
        len(reports) >= 2
        and len({r["seed"] for r in reports}) == len(reports)
        and len({r["weights"]["parent"] for r in reports}) == len(reports),
        "need distinct fits and parents",
    )
    ids = reports[0]["ids"]
    check(
        ids
        and len(set(ids)) == len(ids)
        and all(
            r["private"] is True
            and all(r[k] == reports[0][k] for k in ("ids", "dataset", "indexes", "steps"))
            for r in reports
        ),
        "unpaired results",
    )
    # Missing zero-count categories are legitimate only when the other categories
    # account for every request. Do not let truncated records look error-free.
    requests = len(s.m.q.base.language(s.m.q.TEST)[1])
    for report in reports:
        for arm in ("parent", *s.ARMS):
            rows = report["details"][arm]
            check(len(rows) == len(ids), "incomplete design results")
            for row in rows:
                for prefix in ("", "guarded_"):
                    counts = [
                        row.get(prefix + key, 0)
                        for key in ("correct", "wrong", "correct_question", "missed_edit")
                    ]
                    check(
                        all(type(n) is int and n >= 0 for n in counts) and sum(counts) == requests,
                        "incomplete request results",
                    )
    out = {}
    for k in (
        "iou48",
        "channel_state_accuracy",
        "radius_mae_mm",
        "height_mae_mm",
        "wrong",
        "guarded_wrong",
        "guarded_missed_edit",
    ):
        values = {}
        for arm in ("parent", *s.ARMS):
            a = np.asarray(
                [
                    [
                        row.get(k, 0) if "wrong" in k or "missed" in k else row[k]
                        for row in r["details"][arm]
                    ]
                    for r in reports
                ],
                float,
            )
            check(a.shape == (len(reports), len(ids)) and np.isfinite(a).all(), "missing scores")
            values[arm] = a
        out[k] = dict(
            means={arm: float(a.mean()) for arm, a in values.items()},
            data_delta=s.ev.stats.interval(values["expanded"] - values["control"]),
            loss_delta=s.ev.stats.interval(values["metric"] - values["expanded"]),
            total_delta=s.ev.stats.interval(values["metric"] - values["parent"]),
        )
    sections = {
        arm: {
            k: float(np.mean([r["sections"][arm][k] for r in reports]))
            for k in ("iou", "both_counts")
        }
        for arm in ("raw", "parent", *s.ARMS)
    }
    return dict(private=True, seeds=len(reports), designs=len(ids), metrics=out, sections=sections)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("score")
    for k in ("cache", "parent", "study", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    b = sub.add_parser("compare")
    b.add_argument("reports", type=Path, nargs="+")
    b.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    if args.pop("mode") == "score":
        score(**args)
    else:
        report = compare([json.loads(p.read_text()) for p in args["reports"]])
        with args["output"].open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
