"""Paired replay with checked Gen-29 cases, fresh tube inference and verified edits."""

from formacad._modules import implementation
import argparse
import copy
import os
from pathlib import Path

import numpy as np
from . import (
    generate30,
    generate31,
    grid28,
    loft19_eval,
    organic16 as o,
    profile31,
    recovery23,
    repair29,
    sections23,
    segment31,
    tube30,
)
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check, targets


def edit(folder):
    recipe = copy.deepcopy(read(folder / "recipe.json"))
    if recipe["schema"] == profile31.SCHEMA:
        recipe["height_mm"] *= 1.1
    else:
        recipe["section_scale"][0] *= 1.1
    before = repair29.reopen(folder / "part.step")
    after = generate31.rebuild(recipe, folder / "edited.step")
    check(
        sections23.genus(before) == sections23.genus(after)
        and np.isclose(after.Volume() / before.Volume(), 1.1, rtol=0.001),
        "edit failed",
    )
    o.write(folder / "edited.json", recipe)


def score(tri, mesh, report):
    if mesh is None:
        return None
    return dict(
        iou=loft19_eval.compare(tri, {"fit": mesh}, 96)["fit"]["iou"],
        same_genus=bool(report["tunnels"] == recovery23.source_genus(tri)),
    )


def summarize(rows):
    check(rows and len({r["project"] for r in rows}) == len(rows), "empty or duplicate projects")
    out = dict(projects=len(rows))
    for name in ("gen30", "geometry", "learned"):
        valid = [r[name] for r in rows if r[name] is not None]
        total = sum(v["iou"] for v in valid)
        out[name] = dict(
            returned=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            mean_all=total / len(rows),
            mean_returned=total / len(valid) if valid else None,
        )
    return out


def run(root, baseline, tube, segment, output):
    manifest = read(baseline / "manifest.json")
    check(
        manifest["schema"] == "formacad.benchmark29.v1"
        and manifest["index"] == digest(root / "bounded/index.jsonl"),
        "wrong release",
    )
    for k, v in manifest["implementation"].items():
        check(
            k.isidentifier() and digest(implementation(k)) == v,
            "changed baseline implementation",
        )
    net = tube30.load(tube)
    model = segment31.load(segment, root=root)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=manifest["index"],
            baseline=digest(baseline / "manifest.json"),
            tube=digest(tube),
            segment=digest(segment),
        ),
    )
    rows = []
    for i, item in enumerate(grid28.cohort(root)):
        name = f"case-{i:03}"
        base = baseline / name
        check(read(base / "complete.json")["files"] == inventory(base), "changed baseline")
        project, tri = grid28.source(root, item)
        old = read(base / "score.json")
        check(
            old["project"] == project
            and old["choice"] == read(base / "decision.json")["candidate"],
            "baseline case mismatch",
        )
        folder = output / name
        folder.mkdir()
        previous = old["scores"].get("selected")
        check(bool(previous) == bool(old["choice"]), "missing baseline score")
        if previous is None:
            obs = targets(tri)[1]
            path = folder / "tube"
            path.mkdir()
            decision, mesh = generate30.recover(obs, net, path)
            o.write(path / "decision.json", decision)
            previous = score(tri, mesh, decision)
        row = dict(project=project, gen30=previous)
        for key, weights in (("geometry", None), ("learned", model)):
            if previous is not None:
                row[key] = previous
                continue
            path = folder / key
            path.mkdir()
            report, mesh = generate31.recover(obs, path, weights)
            o.write(path / "decision.json", report)
            if mesh is not None:
                edit(path)
            row[key] = score(tri, mesh, report)
        o.write(folder / "score.json", row)
        rows.append(row)
    check(len(rows) == read(baseline / "summary.json")["projects"], "incomplete cohort")
    result = summarize(rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "tube", "segment", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
