"""Evaluate learned offsets against fixed proposals and uniform tangent voting."""

import argparse
from copy import deepcopy
import os
from pathlib import Path

import torch
import numpy as np

from . import (
    compare21,
    correct22 as c,
    geometry21 as g,
    geometry21_data as data,
    loft19_eval as scan,
    organic16,
)
from .organic16_mesh import check, inspect


def measure(truth, r):
    t = data.mesh(r)
    inspect(t)
    return scan.compare(scan.source_frame(truth, r), {"candidate": t}, 64)["candidate"]["iou"]


def summarize(rows):
    summary = {}
    for group in ("all", "thin", "double"):
        selected = [r for r in rows if group == "all" or r[group]]
        if not selected:
            continue
        methods = [r["methods"] for r in selected]
        summary[group] = {}
        for mode in ("raw", "refined"):
            summary[group][mode] = dict(
                baseline=compare21.paired(methods, mode, mode + "_learned"),
                uniform=compare21.paired(methods, mode + "_uniform", mode + "_learned"),
            )
    return summary


def run(generator, weights, output, count=60, development=False):
    check(0 < count <= 180, "invalid evaluation count")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    gen = g.load(generator)
    model = c.load(weights)
    uniform = deepcopy(model)
    for param in uniform.parameters():
        torch.nn.init.zeros_(param)
    rows = []
    for i in range(count):
        ref, label, a = data.example(360 + i if development else i, test=not development)
        truth = data.mesh(ref)
        methods = {}
        for mode in ("raw", "refined"):
            try:
                recipe, _ = g.generate(gen, a, refine=mode == "refined")
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                for suffix in ("", "_uniform", "_learned"):
                    methods[mode + suffix] = dict(failure=str(e)[:160])
                continue
            for suffix, corrector in (("", None), ("_uniform", uniform), ("_learned", model)):
                try:
                    r, report = (
                        (recipe, {}) if corrector is None else c.correct(corrector, a, recipe)
                    )
                    methods[mode + suffix] = dict(iou=measure(truth, r), **report)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                    methods[mode + suffix] = dict(failure=str(e)[:160])
        rows.append(
            dict(
                index=i,
                thin=label["thin"],
                double=label["operation"].startswith("double"),
                methods=methods,
            )
        )
        if (i + 1) % 10 == 0:
            print("Scored", i + 1, flush=True)
    result = dict(
        development=development,
        groups=summarize(rows),
        scope="Synthetic material IoU, 64 by 64 scanlines on triangulated recipes. Failures score zero. The second member of each pair uses learned correction.",
    )
    organic16.write(output / "rows.json", rows)
    organic16.write(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("generator", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--development", action="store_true")
    os.umask(0o077)
    run(**vars(parser.parse_args()))
