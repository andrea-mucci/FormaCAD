"""Paired STEP fidelity on the same projects, separating the extra measurement arm."""

from formacad._modules import implementation
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from . import benchmark31, challenge32, fidelity33, generate32, generate33, grid28
from . import loft19_eval, organic16 as o, repair29, sections23
from .benchmark28 import digest
from .generate28 import read
from .organic16_mesh import check, targets

ARMS = ("baseline", "original", "extended")


def summarize(rows):
    check(rows and len(set(r["project"] for r in rows)) == len(rows), "empty or duplicate cohort")
    result = dict(projects=len(rows))
    for key in ARMS:
        valid = [r[key] for r in rows if r[key]]
        paired = [(r["baseline"], r[key]) for r in rows if r["baseline"] and r[key]]
        result[key] = dict(
            returned=len(valid),
            same_genus=sum(int(v["same_genus"]) for v in valid),
            mean_all=sum(v["iou"] for v in valid) / len(rows),
            paired=len(paired),
            paired_iou_delta=float(np.mean([b["iou"] - a["iou"] for a, b in paired]))
            if paired
            else None,
            paired_f1_delta=float(np.mean([b["f1"] - a["f1"] for a, b in paired]))
            if paired
            else None,
            lost_overlap=sum(int(b["iou"] < a["iou"] - 1e-6) for a, b in paired),
            lost_genus=sum(int(a["same_genus"] and not b["same_genus"]) for a, b in paired),
            **{
                k: float(np.mean([v[k] for v in valid])) if valid else None
                for k in ("iou", "f1", "p95", "mean")
            },
        )
    return result


def measure(tri, folder):
    if not read(folder / "decision.json")["candidate"]:
        return None
    shape = repair29.reopen(folder / "part.step")
    mesh = loft19_eval.triangles(shape)
    return {
        **benchmark31.score(tri, mesh, dict(tunnels=sections23.genus(shape))),
        **fidelity33.score(tri, mesh),
    }


def exercise(path, choice):
    command = "decrease cut 1 by 10%" if choice == "cuts" else "increase height by 10%"
    edited, restored = path / "edit", path / "undo"
    if generate33.edit(path, command, edited)["status"] != "proposal":
        return "edit_declined"
    if generate33.edit(edited, "undo", restored)["status"] != "proposal":
        return "undo_declined"
    volumes = [repair29.reopen((p / "part.step")).Volume() for p in (path, edited, restored)]
    check(
        volumes[1] > volumes[0]
        and np.isclose(volumes[0], volumes[2], rtol=1e-5)
        and read(restored / "recipe.json") == read(path / "recipe.json"),
        "edit round trip mismatch",
    )
    return "passed"


def case(job):
    root, output, cache, i, item = job
    torch.set_num_threads(1)
    if root is None:
        family, tri = challenge32.fixture(i)
        project = f"{family}-{i}"
    else:
        project, tri = grid28.source(root, item)
    arrays = targets(tri)[1]
    folder = output / f"case-{i:03}"
    folder.mkdir()
    base = folder / "baseline"
    if cache:
        old = cache / folder.name
        saved = read(old / "score.json")
        check(saved["project"] == project, "wrong cached project")
        base = old / "selected"
    else:
        generate32.generate(arrays, base)
    original, extended = folder / "original", folder / "extended"
    a = generate33.select(arrays, base, original)
    b = generate33.select(arrays, original, extended, generate33.observe(tri, arrays))
    # No reference-based metric is available until both selections are final.
    row = dict(project=project, baseline=measure(tri, base), edits={})
    if cache:
        old_score = saved["after"]
        actual = row["baseline"]
        check(
            (actual is None and old_score is None)
            or (
                actual
                and old_score
                and abs(actual["iou"] - old_score["iou"]) < 0.002
                and actual["same_genus"] == old_score["same_genus"]
            ),
            "cached score mismatch",
        )
    for key, prev, path, decision in (
        ("original", "baseline", original, a),
        ("extended", "original", extended, b),
    ):
        choice = decision["candidate"]
        row[key] = row[prev] if choice == "prior" else measure(tri, path)
        if choice not in ("prior", None):
            row["edits"][key] = exercise(path, choice)
    o.write(folder / "score.json", row)
    return row


def run(output, root=None, cache=None, workers=1):
    check(
        (root is None) == (cache is None) and 1 <= workers <= 8,
        "supply both release and cache, or neither",
    )
    items = grid28.cohort(root) if root else range(30)
    index = digest(root / "bounded/index.jsonl") if root else None
    if cache:
        check(read(cache / "manifest.json")["index"] == index, "wrong cached release")
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=index,
            cache=digest(cache / "manifest.json") if cache else None,
            implementation={
                m: digest(implementation(m))
                for m in ("benchmark33", "generate33", "cut33", "section33", "fidelity33")
            },
        ),
    )
    jobs = [(root, output, cache, i, item) for i, item in enumerate(items)]
    if workers == 1:
        rows = list(map(case, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(case, jobs))
    result = summarize(rows)
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
