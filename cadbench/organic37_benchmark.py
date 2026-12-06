"""Retrospective paired evaluation of sparse and full-mesh cage proposals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np

from . import benchmark28, benchmark33, field28, generate33, grid28, loft19_eval
from . import organic16 as o, organic37, organic37_field, repair29, sections23
from .generate28 import read
from .organic16_mesh import check, targets


def propose(arrays, prior, folder, *, model=None, mesh=None):
    """Supply a field model or the complete mesh. Never select with evaluation scores."""
    check((mesh is None) != (model is None), "supply exactly one input mode")
    extra = generate33.observe(mesh, arrays) if mesh is not None else None
    before = None
    tunnels = None
    if read(prior / "decision.json")["candidate"]:
        shape = repair29.reopen(prior / "part.step")
        tunnels = sections23.genus(shape)
        before = generate33.assess(arrays, loft19_eval.triangles(shape), extra)
    decision = dict(
        candidate=None, prior=before, prior_tunnels=tunnels, recommend=False, review_required=True
    )
    folder.mkdir(parents=True)
    try:
        recipe = (
            organic37.infer(mesh) if mesh is not None else organic37_field.predict(model, arrays)
        )
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "part.step"
            shape = organic37.export(recipe, path)
            after = generate33.assess(arrays, loft19_eval.triangles(shape), extra)
            conflict = tunnels is not None and tunnels != recipe["tunnels"]
            recommend = generate33.improves(after, before) and (mesh is not None or not conflict)
            decision.update(
                candidate="cage",
                comparison=after,
                tunnels=recipe["tunnels"],
                topology_disagreement=conflict,
                recommend=bool(recommend),
            )
            o.write(folder / "recipe.json", recipe)
            path.rename(folder / "part.step")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        decision["reason"] = str(exc)
    o.write(folder / "decision.json", decision)
    return decision


def exercise(folder):
    r = read(folder / "recipe.json")
    a = organic37.edit(r, height=1.1)
    b = organic37.edit(a, height=1)
    before = repair29.reopen(folder / "part.step")
    try:
        after = organic37.export(a, folder / "taller.step")
        restored = organic37.export(b, folder / "undo.step")
        check(
            b == r
            and np.isclose(after.Volume(), before.Volume() * 1.1, rtol=1e-6)
            and np.isclose(restored.Volume(), before.Volume(), rtol=1e-6),
            "round trip failed",
        )
        o.write(folder / "taller.json", a)
        o.write(folder / "undo.json", b)
    except ValueError as exc:
        return dict(passed=False, reason=str(exc))
    return dict(passed=True)


def summarize(rows):
    check(rows and len({r["project"] for r in rows}) == len(rows), "empty or duplicate cohort")
    out = dict(projects=len(rows))
    for mode in ("sparse", "mesh"):
        arm = [r[mode] for r in rows]
        stats = dict(
            recommended=sum(r["recommend"] for r in arm),
            edits=sum(r.get("edit", {}).get("passed", False) for r in arm),
        )
        for key in ("prior", "cage", "selected"):
            valid = [r[key] for r in arm if r[key]]
            stats[key] = dict(
                returned=len(valid),
                same_genus=sum(v["same_genus"] for v in valid),
                mean_all=sum(v["iou"] for v in valid) / len(arm),
                **{
                    k: float(np.mean([v[k] for v in valid])) if valid else None
                    for k in ("iou", "f1", "p95")
                },
            )
        paired = [(r["prior"], r["selected"]) for r in arm if r["prior"]]
        stats["lost_iou"] = sum(b["iou"] + 1e-6 < a["iou"] for a, b in paired)
        stats["lost_genus"] = sum(a["same_genus"] and not b["same_genus"] for a, b in paired)
        out[mode] = stats
    return out


def case(job):
    root, baseline, weights, output, i, item = job
    model = field28.load(weights)
    project, tri = grid28.source(root, item)
    arrays = targets(tri)[1]
    name = f"case-{i:03}"
    base = baseline / name
    old = read(base / "score.json")
    check(old["project"] == project, "wrong cached project")
    row = dict(project=project, source_faces=len(tri))
    for mode, key, kwargs in (
        ("sparse", "original", dict(model=model)),
        ("mesh", "extended", dict(mesh=tri)),
    ):
        folder = output / name / mode
        decision = propose(arrays, base / key, folder, **kwargs)
        prior = benchmark33.measure(tri, base / key)
        check(
            (prior is None and old[key] is None)
            or (
                prior
                and old[key]
                and abs(prior["iou"] - old[key]["iou"]) < 0.002
                and prior["same_genus"] == old[key]["same_genus"]
            ),
            "changed incumbent",
        )
        cage = benchmark33.measure(tri, folder)
        adopt = decision["recommend"]
        row[mode] = dict(prior=prior, cage=cage, recommend=adopt, selected=cage if adopt else prior)
        if cage:
            row[mode]["edit"] = exercise(folder)
    o.write(output / name / "score.json", row)
    print(i + 1, flush=True)
    return row


def run(root, baseline, weights, output, workers=1):
    index = benchmark28.digest(root / "bounded/index.jsonl")
    check(read(baseline / "manifest.json")["index"] == index, "wrong release")
    field28.check_release(weights, root)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=index,
            weights=benchmark28.digest(weights),
            baseline=benchmark28.digest(baseline / "manifest.json"),
            implementation={
                p.name: benchmark28.digest(p) for p in Path(__file__).parent.glob("organic37*.py")
            },
        ),
    )
    check(1 <= workers <= 4, "invalid worker count")
    jobs = [
        (root, baseline, weights, output, i, item) for i, item in enumerate(grid28.cohort(root))
    ]
    if workers == 1:
        rows = list(map(case, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(case, jobs))
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "baseline", "weights", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
