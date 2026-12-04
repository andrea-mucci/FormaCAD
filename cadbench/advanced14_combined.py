"""Check the complete Gen-14 router against the frozen advanced plate cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path
import sys

from . import advanced14_eval as trial, bench14, gen14
from .hybrid_native import require


@cache
def model():
    return gen14.load()


def evaluate(batch):
    refs = [trial.reference(batch[0], edited) for edited in (False, True)]
    return [
        dict(
            pair=row["pair"],
            suite=row["suite"],
            gen14=trial.score(row, "gen14", refs, parser=model()),
        )
        for row in batch
    ]


def run(jobs):
    source = Path(__file__).resolve().parents[1] / "results/gen14/advanced.json"
    tasks = list(trial.cases())
    prior = json.loads(source.read_text())["rows"]
    require(
        all(all(p[k] == v for k, v in row.items()) for row, p in zip(tasks, prior, strict=True)),
        "Changed cases",
    )
    files = [source, Path(gen14.__file__)]
    if "pattern14" in files[1].read_text():
        files.append(files[1].with_name("pattern14.py"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    pairs = {}
    for row in sorted(tasks, key=lambda r: r["suite"] != "prose"):
        pairs.setdefault(row["pair"], []).append(row)
    outputs = {}
    with ProcessPoolExecutor(jobs, initializer=bench14.base.b.worker) as pool:
        for batch in pool.map(evaluate, pairs.values()):
            for row in batch:
                outputs[row["pair"], row["suite"]] = row["gen14"]
                if row["suite"] == "prose":
                    print(row, flush=True, file=sys.stderr)
    rows = [
        dict(pair=r["pair"], suite=r["suite"], gen14=outputs[r["pair"], r["suite"]]) for r in tasks
    ]
    totals = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r["gen14"] for r in rows if r["suite"] == suite]
        totals[suite] = dict(
            n=len(group),
            passed=sum(r["passed"] for r in group),
            **{
                k: sum(r["outcome"] == k for r in group)
                for k in ("verified", "wrong_direct", "refused", "asked")
            },
        )
    require(
        all(hashes[p.name] == hashlib.sha256(p.read_bytes()).hexdigest() for p in files),
        "Changed sources",
    )
    return dict(source=hashes, weights=bench14.weights(), totals=totals, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, allow_nan=False))
