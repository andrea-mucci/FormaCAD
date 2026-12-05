"""Fixed synthetic reconstruction comparison, including rejected proposals."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
import torch

from . import (
    compare21,
    generate20 as old,
    generate20_data as prior,
    geometry21 as g,
    geometry21_data as data,
    loft19,
    loft19_eval as score,
)
from .organic16 import write
from .organic16_mesh import check, inspect


STEP_CASES = (0, 3, 4, 6, 7)


def skipped_exports(rows):
    return [
        dict(index=r["index"], failure=r["methods"]["joint"]["failure"])
        for r in rows
        if r["index"] in STEP_CASES and "failure" in r["methods"]["joint"]
    ]


def proposals(model, large, previous, arrays, legacy=False):
    for name, m, mode, refine in [
        ("gen20", previous, ("points", "views"), False),
        ("network", model, ("points", "views"), False),
        ("large_network", large, ("points", "views"), False),
        ("points", model, ("points",), True),
        ("views", model, ("views",), True),
        ("joint", model, ("points", "views"), True),
        ("large_joint", large, ("points", "views"), True),
    ]:
        try:
            recipe, report = (
                old.generate(m, arrays) if name == "gen20" else g.generate(m, arrays, mode, refine)
            )
            tri = prior.mesh(recipe) if legacy and name == "gen20" else data.mesh(recipe)
            inspect(tri)
            yield name, recipe, report, tri, None
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            yield name, None, None, None, str(exc)[:180]


def aggregate(rows):
    summary = {}
    for name in rows[0]["methods"]:
        subsets = {}
        for key, pick in [
            ("all", lambda r: True),
            ("thin", lambda r: r["thin"]),
            ("double", lambda r: r["operation"].startswith("double")),
        ]:
            subset = [r["methods"][name] for r in rows if pick(r)]
            if not subset:
                continue
            subsets[key] = dict(
                n=len(subset),
                scored=sum("failure" not in v for v in subset),
                correct=sum(v["correct"] for v in subset),
                mean_iou=float(np.mean([v["iou"] for v in subset])),
                median_iou=float(np.median([v["iou"] for v in subset])),
            )
        summary[name] = subsets
    return summary


def run(weights, large, previous, output, count=60, native=False, legacy=False):
    check(10 <= count <= 300 and count % 10 == 0, "expected a balanced multiple of ten")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    small, big, baseline = g.load(weights), g.load(large), old.load(previous)
    rows = []
    exports = []
    for i in range(count):
        if legacy:
            truth, ratio, harmonic, arrays = prior.example(i, test=True)
            label = dict(operation=old.KINDS[i % 3], ratio=ratio, harmonic=harmonic, thin=False)
            source = prior.mesh(truth)
        else:
            truth, label, arrays = data.example(i, test=True)
            source = data.mesh(truth)
        row = dict(index=i, **label, methods={})
        for name, r, report, t, failure in proposals(small, big, baseline, arrays, legacy):
            result = dict(correct=False, iou=0.0)
            if failure is not None:
                result["failure"] = failure
            else:
                local = score.source_frame(source, r)
                result.update(
                    predicted=report["operation"],
                    correct=label["operation"] == report["operation"],
                    iou=score.compare(local, {"model": t}, 64)["model"]["iou"],
                )
                if not legacy and name == "joint" and i in STEP_CASES:
                    d = output / f"case-{i}"
                    checks = loft19.export(r, d, native and i in (3, 6))
                    np.savez_compressed(d / "input.npz", **arrays)
                    write(d / "prediction.json", report)
                    write(d / "reference.json", truth)
                    actual = score.triangles(cq.importers.importStep(str(d / "part.step")).val())
                    exports.append(
                        dict(
                            index=i,
                            native_states=len(checks.get("native", [])),
                            step_iou=score.compare(local, {"step": actual}, 64)["step"]["iou"],
                        )
                    )
            row["methods"][name] = result
        rows.append(row)
        if (i + 1) % 10 == 0:
            print("Scored", i + 1, flush=True)
    summary = dict(
        parameters={
            name: sum(p.numel() for p in m.parameters())
            for name, m in (("gen20", baseline), ("small", small), ("large", big))
        },
        count=count,
        scores=aggregate(rows),
        paired=compare21.compare(dict(rows=rows)),
        exports=exports,
        skipped_exports=[] if legacy else skipped_exports(rows),
        scope="Project-generated odd angular harmonics held out from Gen-21 training. IoU on triangulated recipes using 64 by 64 scanlines per source/prediction pair. Failed proposals count as zero and incorrect. Oriented refinement uses point normals. Five small joint predictions selected in advance for STEP checks, two for native height checks.",
    )
    if legacy:
        summary["scope"] = (
            "Replay on Gen-20 synthetic test shapes using that generator and its original triangulation for Gen-20. Same pairwise IoU and failure accounting. No native exports."
        )
    write(output / "rows.json", rows)
    write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "large", "previous", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--native", action="store_true")
    p.add_argument("--legacy", action="store_true")
    os.umask(0o077)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
