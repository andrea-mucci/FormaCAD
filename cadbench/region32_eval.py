"""Compare Gen-31 and stepped recovery on independently constructed CAD booleans."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy.spatial.transform import Rotation

from . import benchmark31, generate31, loft19_eval, organic16 as o, region32, repair29, sections23
from .organic16_mesh import check, targets


def box(x, y, z, w, d, h):
    return cq.Solid.makeBox(w, d, h, (x - w / 2, y - d / 2, z))


def fixture(i, seed=32800):
    rng = np.random.default_rng(seed + i)
    h, floor = rng.uniform(17, 23), rng.uniform(5, 9)
    solid = box(0, 0, 0, 60, 40, h)
    family = ("blind", "fork", "counterbore", "bridge", "island")[i % 5]
    if family == "blind":
        solid = solid.cut(box(*rng.uniform(-3, 3, 2), floor, 25, 19, h))
    elif family == "fork":
        solid = solid.cut(box(rng.uniform(-3, 3), 0, floor, 20, 44, h))
    elif family == "counterbore":
        for radius, z in [(13, floor), (7, -1)]:
            solid = solid.cut(cq.Solid.makeCylinder(radius, h + 2, (0, 0, z)))
    elif family == "bridge":
        solid = solid.cut(box(0, 0, floor, 22, 44, h - floor - 4))
    else:
        recess = box(0, 0, floor, 38, 28, h).cut(box(0, 0, floor - 1, 14, 12, h + 2))
        solid = solid.cut(recess)
    tri = loft19_eval.triangles(solid)
    rotation = Rotation.random(random_state=rng).as_matrix() if (i // 5) % 2 else np.eye(3)
    return family, tri @ rotation + rng.uniform(-40, 40, 3)


def edit(folder):
    recipe = json.loads((folder / "recipe.json").read_text())
    before = repair29.reopen(folder / "part.step")
    after = region32.export(region32.scaled(recipe, 1.1), folder / "edited.step")
    check(
        sections23.genus(before) == sections23.genus(after)
        and np.isclose(after.Volume() / before.Volume(), 1.1, rtol=0.001),
        "failed thickness edit",
    )


def summary(scores):
    valid = [v for v in scores if v is not None]
    total = sum(v["iou"] for v in valid)
    return dict(
        projects=len(scores),
        returned=len(valid),
        same_genus=sum(v["same_genus"] for v in valid),
        mean_all=total / len(scores),
        mean_returned=total / len(valid) if valid else None,
    )


def evaluate(folder, name, tri, arrays):
    method = generate31.recover if name == "gen31" else region32.recover
    detail, mesh = method(arrays, folder)
    o.write(folder / "decision.json", detail)
    score = benchmark31.score(tri, mesh, detail)
    if mesh is not None and name == "region":
        edit(folder)
    o.write(folder / "score.json", dict(score=score))


def run(output, count, seed, timeout=45, blind_controls=False):
    check(1 <= count <= 512 and 1 <= timeout <= 3600, "invalid count or timeout")
    output.mkdir(parents=True)
    # Native matching and kernel operations can outlive Python signal handlers.
    # A deadline counts as no return and remains visible in the aggregate.
    if "forkserver" in mp.get_all_start_methods():
        mp.set_forkserver_preload(["cadbench.region32", "cadbench.benchmark31"])
        ctx = mp.get_context("forkserver")
    else:
        ctx = mp.get_context("spawn")
    rows = []
    timeouts = dict(gen31=0, region=0)
    if blind_controls:
        from . import profile31_eval

        cases = [
            (family, i)
            for family, blind, indices in profile31_eval.SUITES
            if blind
            for i in indices
        ]
    else:
        cases = [(None, i) for i in range(count)]
    for family, i in cases:
        if blind_controls:
            tri, pockets = profile31_eval.plate(i, blind=True)
        else:
            family, tri = fixture(i, seed)
        arrays = targets(tri)[1]
        row = dict(family=family)
        for name in timeouts:
            folder = output / f"case-{i:03}" / name
            folder.mkdir(parents=True)
            proc = ctx.Process(target=evaluate, args=(folder, name, tri, arrays))
            proc.start()
            proc.join(timeout)
            if proc.is_alive():
                proc.kill()
                proc.join()
                timeouts[name] += 1
                row[name] = None
                o.write(folder / "timeout.json", dict(seconds=timeout))
            else:
                check(proc.exitcode == 0, "evaluation worker failed")
                row[name] = json.loads((folder / "score.json").read_text())["score"]
            proc.close()
        if blind_controls:
            row["correct_pockets"] = False
            if row["region"]:
                recipe = json.loads((output / f"case-{i:03}" / "region/recipe.json").read_text())
                holes = [sum(len(part["holes"]) for part in layer) for layer in recipe["layers"]]
                row["correct_pockets"] = bool(
                    sorted(holes) == [0, pockets] and row["region"]["same_genus"]
                )
        rows.append(row)
    result = dict(
        seed=None if blind_controls else seed,
        timeout_seconds=timeout,
        timeouts=timeouts,
        verified_thickness_edits=sum(r["region"] is not None for r in rows),
        retry_after_gen31=summary([r["gen31"] or r["region"] for r in rows]),
        **{name: summary([r[name] for r in rows]) for name in ("gen31", "region")},
        families={
            family: summary([r["region"] for r in rows if r["family"] == family])
            for family in sorted({r["family"] for r in rows})
        },
    )
    if blind_controls:
        result["correct_pocket_counts"] = sum(r["correct_pockets"] for r in rows)
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=32800)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument(
        "--blind-controls",
        action="store_true",
        help="reuse the 12 Gen-31 blind plate controls, ignoring seed and count",
    )
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
