"""Compare two observation models on fresh independently tessellated smooth solids."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from . import precision42_eval, surface42, reconstruct42_eval as e

c = e.c
START = 12700000


def case(job):
    folder, index, editor = job
    folder.mkdir()
    source = folder / "nominal.step"
    shape = c.audit.multi29_step.build(c.audit.organic28.design(index))
    shape.exportStep(str(source))
    obs = precision42_eval.remesh(source, index, noise=0.1)
    f = surface42.p.m.data
    draft = f.predict(f.model(editor), obs)
    nominal = c.audit.measure(shape)
    links = c.links(shape, nominal)
    rows = {}
    for name, solver in (("faceted", surface42.p), ("smooth", surface42)):
        try:
            recipe, fit = solver.refine(obs, draft)
            geometry = e.r.export(recipe, folder / (name + ".step"))
            rows[name] = dict(
                recipe=recipe, fit=fit, **e.score(geometry, nominal, links, fit["questions"])
            )
        except (ValueError, RuntimeError) as exc:
            rows[name] = dict(error=str(exc))
    c.organic16.write(folder / "score.json", rows)
    print(index, flush=True)
    return rows


def run(editor, output, count, workers):
    e.check(1 <= count <= 256 and 1 <= workers <= 8, "invalid study size")
    before = c.digest(editor)
    output.mkdir(parents=True, mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(case, ((output / str(i), i, editor) for i in range(START, START + count)))
        )
    e.check(before == c.digest(editor), "changed editor")
    summary = {k: e.aggregate([r[k] for r in rows]) for k in ("faceted", "smooth")}
    c.organic16.write(
        output / "summary.json",
        dict(**e.r.s.PRIVATE, editor=before, start=START, count=count, summary=summary),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("editor", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--workers", type=int, default=2)
    print(run(**vars(p.parse_args())))
