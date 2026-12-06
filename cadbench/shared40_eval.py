"""Compare continuation and width on identical designs, requests and section masks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import shared39_eval as ev, shared39_compare as stats, shared40_train as fit
from .organic16_mesh import check

m, q, c, tr = fit.m, fit.q, fit.c, fit.tr


def pairs(prob):
    return np.asarray([[m.base.holes(mask) for mask in row] for row in (prob >= 0.5).cpu().numpy()])


def sections(prob, target):
    return dict(
        iou=ev.overlap(prob, target),
        both_counts=float((pairs(prob) == pairs(target)).all(1).mean()),
    )


@torch.inference_mode()
def score(old, cache, parent, study, output, workers, device, wide_factor=None):
    check(1 <= workers <= 8 and not output.exists(), "invalid workers or existing output")
    hashes = fit.lineage(old, cache, parent)
    manifest = fit.data.read(cache)
    previous = fit.data.read(old)["hashes"]
    sources = dict(
        new=manifest["new"],
        releases={k: r["indexes"] for k, r in manifest["releases"].items()},
        previous={k: previous[k] for k in ("dataset", "paired", "new", "extra")},
    )
    models = {"parent": m.base.load(parent)}
    weights = {"parent": tr.digest(parent)}
    run = None
    sizes = m.SIZES if wide_factor is None else (f"wide{wide_factor}",)
    for size in sizes:
        path = study / (size + ".pt")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        key = obj["seed"], obj["steps"]
        check(
            obj["hashes"] == hashes and obj["size"] == size and (run is None or key == run),
            "mismatched checkpoint",
        )
        run = key
        models[size] = m.load(path)
        weights[size] = tr.digest(path)
    results = {}
    details = {}
    identities = {}
    with ProcessPoolExecutor(workers) as pool:
        for split, root, k in (
            ("fresh", cache, "test"),
            ("previous", old, "test"),
            ("external", cache, "external"),
            ("historical", old, "real_test"),
        ):
            a = c.read(root, k)
            planes = a["planes"]
            t = a.get("t", torch.zeros(1, 11, 130))
            results[split] = {"raw": sections(a["raw"], a["truth"])}
            details[split] = {}
            for name, net in models.items():
                obs, maps, _ = net.bridge(t, planes)
                results[split][name] = dict(sections=sections(maps.sigmoid(), a["truth"]))
                if "ids" not in a:
                    continue
                identities[split] = a["ids"]
                counts = (3 * planes[:, -2:, 0, 0]).round().long()

                # Run batched language inference on GPU, then inspect each reconstructed mesh on CPU.
                def predict(x, w, editor=net.editor.to(device)):
                    return tuple(v.cpu() for v in editor(x.to(device), w.to(device)))

                metrics, rows = ev.score(predict, obs, a["ids"], pool, counts)
                results[split][name].update(metrics)
                details[split][name] = rows
                if name == sizes[-1] and split == "fresh":
                    swapped = net.bridge(t, planes.roll(1, 0))[0]
                    metrics, rows = ev.score(predict, swapped, a["ids"], pool, counts)
                    # A swap tests dependence on field evidence. Omit guard metrics computed with original counts.
                    results[split]["swapped"] = {
                        k: v for k, v in metrics.items() if not k.startswith("guarded_")
                    }
                    details[split]["swapped"] = [
                        {k: v for k, v in r.items() if not k.startswith("guarded_")} for r in rows
                    ]
                net.editor.cpu()
            print(split, results[split], flush=True)
    q.tools34.save(
        output,
        dict(
            private=True,
            sources=sources,
            seed=run[0],
            steps=run[1],
            weights=weights,
            results=results,
            details=details,
            identities=identities,
        ),
    )


def compare(reports):
    check(
        len(reports) >= 2 and len({r["seed"] for r in reports}) == len(reports),
        "expected independent seeds",
    )
    ids = reports[0]["identities"]
    check(
        all(
            r["private"] is True
            and r["identities"] == ids
            and r["steps"] == reports[0]["steps"]
            and r["sources"] == reports[0]["sources"]
            for r in reports
        ),
        "mismatched studies",
    )
    out = {}
    for split, indices in ids.items():
        check(len(set(indices)) == len(indices) > 0, "invalid designs")
        out[split] = {}
        for k in ("channel_state_accuracy", "iou48", "wrong", "guarded_wrong"):
            arms = {}
            for name in ("parent", *m.SIZES):
                a = np.asarray(
                    [
                        [
                            row.get(k, 0) if k.endswith("wrong") else row[k]
                            for row in r["details"][split][name]
                        ]
                        for r in reports
                    ],
                    float,
                )
                check(a.shape == (len(reports), len(indices)), "missing scores")
                arms[name] = a
            out[split][k] = dict(
                means={n: float(a.mean()) for n, a in arms.items()},
                compact_minus_parent=stats.interval(arms["compact"] - arms["parent"]),
                large_minus={
                    n: stats.interval(arms["large"] - arms[n]) for n in ("parent", "compact")
                },
            )
    return dict(private=True, seeds=len(reports), results=out)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("score")
    for k in ("old", "cache", "parent", "study", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--wide-factor", type=int, choices=range(3, 17))
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    b = sub.add_parser("compare")
    b.add_argument("reports", type=Path, nargs="+")
    b.add_argument("--output", type=Path, required=True)
    args = vars(p.parse_args())
    if args.pop("command") == "score":
        score(**args)
    else:
        check(not args["output"].exists(), "use a fresh report")
        q.tools34.save(
            args["output"], compare([json.loads(v.read_text()) for v in args["reports"]])
        )
