"""Exploratory replay with additional rounded dimensions and independent section checks."""

import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.channel_step as channel_step_module
import formacad.inspect.connections as connections_module
import formacad.solvers.dimensions as dimensions_module
import formacad.data.fluted as fluted_module
import formacad.solvers.metric_fit as metric_fit_module
import formacad.solvers.reconstruction as reconstruction_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import formacad.solvers.measured_profile as measured_profile_module
import formacad.eval.reconstruction_scores as reconstruction_scores_module


def readings(measured):
    values = dimensions_module.values(measured)
    return dict(
        values_mm={k: round(v[0], 2) for k, v in values.items() if v and k != "height"},
        tolerance_mm=0.01,
    )


def sections(shape, reference):
    try:
        errors = [
            measured_profile_module.compare_loops(
                loops, measured_profile_module.section(shape, z, 2304)
            )
            for z, loops in reference
        ]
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
    connections_module.check(connections_module.digest(draft) == saved["step"], "changed draft")
    original = channel_step_module.build(fluted_module.design(index))
    expected = metric_fit_module.measure(original)
    nominal = channel_repair_module.reopen(source)
    connections_module.check(
        metric_fit_module.passes(
            metric_fit_module.compare(expected, metric_fit_module.measure(nominal)), 0.001
        ),
        "wrong source",
    )
    links = connections_module.links(original, expected)
    locks = readings(expected)
    z = [v * expected["spans"][2] for v in measured_profile_module.VERIFY]
    reference = [(h, measured_profile_module.section(nominal, h, 2048)) for h in z]
    baseline = dict(saved, sections=sections(channel_repair_module.reopen(draft), reference))
    dest = out / (str(index) + ".step")
    try:
        recipe = reconstruction_module.constrain(saved["recipe"], locks)
        geometry = reconstruction_module.export(recipe, dest)
        errors = reconstruction_module.lock_errors(geometry["measured"], locks)
        locked = dict(
            recipe=recipe,
            errors=errors,
            sections=sections(channel_repair_module.reopen(dest), reference),
            **reconstruction_scores_module.score(geometry, expected, links, saved["questions"]),
        )
    except (ValueError, RuntimeError) as exc:
        locked = dict(error=str(exc))
    print(index, flush=True)
    return dict(locks=locks, baseline=baseline, locked=locked)


def summarize(rows):
    summary = reconstruction_scores_module.aggregate(rows)

    def within(row, t):
        return (
            row.get("transfer")
            and metric_fit_module.passes(row["result"], t)
            and row["paired"][str(t)] == "within_limits"
            and row["sections"].get("maximum_mm", float("inf")) <= t
        )

    summary["including_sections"] = {
        str(t): sum(bool(within(row, t)) for row in rows) for t in metric_fit_module.BANDS
    }
    return summary


def run(study, output, workers):
    connections_module.check(1 <= workers <= 8, "invalid worker count")
    path = study / "summary.json"
    before = connections_module.digest(path)
    meta = json.loads(path.read_text())
    connections_module.check(
        meta["private"] is True and 1 <= meta["count"] <= 256, "invalid replay"
    )
    output.mkdir(parents=True, mode=0o700)
    ids = range(meta["start"], meta["start"] + meta["count"])
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(case, ((study / str(i), output, i) for i in ids)))
    connections_module.check(connections_module.digest(path) == before, "changed study")
    summary = {k: summarize([row.get(k, {}) for row in rows]) for k in ("baseline", "locked")}
    sources_module.write(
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "p": "measured_profile_module",
        "e": "reconstruction_scores_module",
        "c": "connections_module",
    },
)
