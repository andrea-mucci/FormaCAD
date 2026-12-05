"""Paired reconstruction with multiple training seeds on both fixed synthetic suites."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import (
    compare21,
    correct22,
    generate20,
    generate20_data,
    geometry21,
    geometry21_data as data,
    geometry21_eval,
    loft19_eval as score,
    organic16 as o,
    pipeline22,
    unified22,
)
from .organic16_mesh import check, inspect


def evaluate(source, label, produce):
    try:
        recipe, report = produce()
        tri = data.mesh(recipe)
        inspect(tri)
        result = score.compare(score.source_frame(source, recipe), {"shape": tri}, 64)["shape"]
        return dict(
            iou=result["iou"],
            correct=report["operation"] == label,
            raw_fallback=report.get("raw_fallback", False),
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return dict(iou=0.0, correct=False, failure=str(exc)[:180])


def corrected(model, correction, arrays):
    recipe, report = pipeline22.initial(model, arrays)
    return correct22.correct(correction, arrays, recipe)[0], report


def suite(models, baseline, correction, count, legacy):
    rows = []
    for i in range(count):
        if legacy:
            truth, _, _, a = generate20_data.example(i, test=True)
            source = generate20_data.mesh(truth)
            label = dict(operation=generate20.KINDS[i % 3], thin=False)
        else:
            truth, label, a = data.example(i, test=True)
            source = data.mesh(truth)
        m = models[0]

        def test(fn):
            return evaluate(source, label["operation"], fn)

        methods = dict(
            baseline=test(lambda: geometry21.generate(baseline, a)),
            raw=test(lambda: unified22.generate(m, a, refine=False)),
            refined=test(lambda: unified22.generate(m, a)),
            points=test(lambda: unified22.generate(m, a, modalities=("points",))),
            views=test(lambda: unified22.generate(m, a, modalities=("views",))),
        )
        for j, net in enumerate(models):
            suffix = f"_{j + 1}" if j else ""
            methods["unified" + suffix] = test(lambda net=net: pipeline22.initial(net, a))
            methods["corrected" + suffix] = test(lambda net=net: corrected(net, correction, a))
        rows.append(dict(index=i, methods=methods, **label))
        if (i + 1) % 10 == 0:
            print("Scored", i + 1, flush=True)
    return rows


def summary(rows, n):
    scores = geometry21_eval.aggregate(rows)
    pairs = [("baseline", "refined"), ("refined", "unified"), ("unified", "corrected")]
    seeds = {}
    for name in ("unified", "corrected"):
        values = [scores[name + (f"_{j + 1}" if j else "")]["all"]["mean_iou"] for j in range(n)]
        seeds[name] = dict(
            means=values,
            mean=float(np.mean(values)),
            sd=float(np.std(values, ddof=1)) if n > 1 else None,
        )
    return dict(
        count=len(rows),
        scores=scores,
        across_fits=seeds,
        fallback_count=sum(r["methods"]["unified"].get("raw_fallback", False) for r in rows),
        paired={
            b + "_minus_" + a: compare21.paired([r["methods"] for r in rows], a, b)
            for a, b in pairs
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "correction", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--unified", type=Path, nargs="+", required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--legacy", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    check(10 <= args.count <= 300 and args.count % 10 == 0, "use a balanced multiple of ten")
    check(
        len({o.digest(f.read_bytes()) for f in args.unified}) == len(args.unified),
        "duplicate checkpoints",
    )
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    models = [unified22.load(f) for f in args.unified]
    rows = suite(
        models,
        geometry21.load(args.baseline),
        correct22.load(args.correction),
        args.count,
        args.legacy,
    )
    o.write(args.output / "rows.json", rows)
    o.write(
        args.output / "summary.json",
        dict(suite="legacy" if args.legacy else "gen21", **summary(rows, len(models))),
    )
