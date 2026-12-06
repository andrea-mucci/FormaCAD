"""Blind recipe recovery from STEP, with independent checks after a prescribed height change."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

from . import profile41 as p


def case(job):
    root, index, tolerance = job
    folder = root / str(index)
    folder.mkdir()
    original = p.organic28.design(index)
    source = folder / "source.step"
    p.multi29_step.build(original).exportStep(str(source))
    row = dict(index=index, recovered=False, edited=False)
    try:
        report = p.run(source, folder / "draft", tolerance)
        row.update(
            recovered=True,
            unobserved=report["unobserved"],
            dimension_error=report["dimensions"]["largest_matched_error_mm"],
            section_error=max(report["section_errors_mm"]),
        )
        recipe = json.loads((folder / "draft/record.json").read_text())["recipe"]

        # Use the same relative edit on inferred and source graphs independently.
        def edit(r):
            return dict(r, height_mm=r["height_mm"] * 1.1)

        target = p.multi29_step.build(edit(original))
        revised = edit(recipe)
        meta, _ = p.organic28.sample(revised)
        step = folder / "edited.step"
        p.multi29_step.export(revised, meta, step)
        result = p.inspect(target, p.audit.repair29.reopen(step), tolerance)
        row.update(
            edited=True,
            edited_error=max(result["section_errors_mm"]),
            edited_dimension_error=result["dimensions"]["largest_matched_error_mm"],
        )
    except (ValueError, RuntimeError) as exc:
        row["reason"] = str(exc)
    p.organic16.write(folder / "score.json", row)
    print(row, flush=True)
    return row


def run(output, count, workers, tolerance, start=9700000):
    p.check(
        1 <= workers <= 8 and 1 <= count <= 1000 and 0.001 <= tolerance <= 0.5, "invalid settings"
    )
    p.check(start >= 9600000, "choose a separate evaluation range")
    output.mkdir(parents=True, mode=0o700)
    jobs = [
        (output, i, tolerance) for i in [*range(7300000, 7300006), *range(start, start + count)]
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(case, jobs))
    summary = {}
    for key, items in (("previous", rows[:6]), ("fresh", rows[6:])):
        summary[key] = dict(
            attempts=len(items),
            recovered=sum(r["recovered"] for r in items),
            edited=sum(r["edited"] for r in items),
            **{
                k: max((r[k] for r in items if k in r), default=None)
                for k in (
                    "dimension_error",
                    "section_error",
                    "edited_error",
                    "edited_dimension_error",
                )
            },
        )
    p.organic16.write(
        output / "summary.json",
        dict(private=True, tolerance_mm=tolerance, summary=summary, rows=rows),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=9700000)
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=0.01)
    print(run(**vars(parser.parse_args())))
