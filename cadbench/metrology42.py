"""Exploratory replay with additional rounded dimensions and independent section checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

from . import profile41 as p, reconstruct42_eval as e

c = e.c


def readings(measured):
    values = e.r.dimensions40.values(measured)
    return dict(
        values_mm={k: round(v[0], 2) for k, v in values.items() if v and k != "height"},
        tolerance_mm=0.01,
    )


def sections(shape, reference):
    try:
        errors = [p.compare_loops(loops, p.section(shape, z, 2304)) for z, loops in reference]
        return dict(errors_mm=errors, maximum_mm=max(errors))
    except (ValueError, RuntimeError) as exc:
        return dict(error=str(exc))


def case(job):
    folder, out, index = job
    saved = json.loads((folder / "score.json").read_text())["smooth"]
    if "error" in saved:
        return dict(error=saved["error"])
    source = folder / "nominal.step"
    draft = folder / "smooth.step"
    c.check(c.digest(draft) == saved["step"], "changed draft")
    original = c.audit.multi29_step.build(c.audit.organic28.design(index))
    expected = c.audit.measure(original)
    nominal = c.audit.repair29.reopen(source)
    c.check(
        c.audit.passes(c.audit.compare(expected, c.audit.measure(nominal)), 0.001), "wrong source"
    )
    links = c.links(original, expected)
    locks = readings(expected)
    z = [v * expected["spans"][2] for v in p.VERIFY]
    reference = [(h, p.section(nominal, h, 2048)) for h in z]
    baseline = dict(saved, sections=sections(c.audit.repair29.reopen(draft), reference))
    dest = out / (str(index) + ".step")
    try:
        recipe = e.r.constrain(saved["recipe"], locks)
        geometry = e.r.export(recipe, dest)
        errors = e.r.lock_errors(geometry["measured"], locks)
        locked = dict(
            recipe=recipe,
            errors=errors,
            sections=sections(c.audit.repair29.reopen(dest), reference),
            **e.score(geometry, expected, links, saved["questions"]),
        )
    except (ValueError, RuntimeError) as exc:
        locked = dict(error=str(exc))
    print(index, flush=True)
    return dict(locks=locks, baseline=baseline, locked=locked)


def summarize(rows):
    summary = e.aggregate(rows)

    def within(row, t):
        return (
            row.get("transfer")
            and c.audit.passes(row["result"], t)
            and row["paired"][str(t)] == "within_limits"
            and row["sections"].get("maximum_mm", float("inf")) <= t
        )

    summary["including_sections"] = {
        str(t): sum(bool(within(row, t)) for row in rows) for t in c.audit.BANDS
    }
    return summary


def run(study, output, workers):
    c.check(1 <= workers <= 8, "invalid worker count")
    path = study / "summary.json"
    before = c.digest(path)
    meta = json.loads(path.read_text())
    c.check(meta["private"] is True and 1 <= meta["count"] <= 256, "invalid replay")
    output.mkdir(parents=True, mode=0o700)
    ids = range(meta["start"], meta["start"] + meta["count"])
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(case, ((study / str(i), output, i) for i in ids)))
    c.check(c.digest(path) == before, "changed study")
    summary = {k: summarize([row.get(k, {}) for row in rows]) for k in ("baseline", "locked")}
    c.organic16.write(
        output / "summary.json",
        dict(private=True, exploratory=True, source=before, summary=summary, rows=rows),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p_args = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "output"):
        p_args.add_argument("--" + k, type=Path, required=True)
    p_args.add_argument("--workers", type=int, default=2)
    print(run(**vars(p_args.parse_args())))
