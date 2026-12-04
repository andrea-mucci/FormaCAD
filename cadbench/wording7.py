"""Compare full pipelines on held operation orders, synthetic restatements and fresh prose."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path

from . import bench7, gen6, gen7, whole7_data, wording7_cases as cases
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import GEOMETRY_SIZES, compile_graph, oracle

DIGEST = "da01d89ee0f3ee6834091eabf2792154cf496c32f1344f1d55d55be9195a5a92"


def reference(layout):
    p = dict(width=118, depth=68, thickness=9)
    relations = {}
    features = []
    for i, (kind, *args) in enumerate(layout, 1):
        f = dict(kind=kind, mirror="none", x_from="center", y_from="center")
        for k, value in zip(("x", "y", *GEOMETRY_SIZES[kind]), args, strict=True):
            key = f"f{i}_{k}"
            f[k] = key
            if isinstance(value, str):
                relations[key] = dict(
                    source=value.lstrip("-"), scale=-1 if value.startswith("-") else 1, offset=0
                )
            else:
                p[key] = value
        features.append(f)
    r = dict(parameters=p, features=features, edits=[])
    if relations:
        r["relations"] = relations
    return r


def inputs():
    require(bench7.base.b.digest(Path(cases.__file__)) == DIGEST, "Changed wording probes")
    yield from whole7_data.evaluation()
    for i, (layout, prompts) in enumerate(cases.LAYOUTS, 1):
        for j, text in enumerate(prompts):
            yield dict(
                suite=("labelled", "conversational", "compact")[j],
                layout=i,
                text=cases.PREFIX + text,
                request=reference(layout),
            )
    for text in cases.INVALID:
        yield dict(suite="refuse", text=cases.PREFIX + text, request=None)


@cache
def model(version):
    return dict(gen6=gen6, gen7=gen7)[version].load()


def evaluate(case):
    target = case["request"]
    row = dict(case)
    if target:
        # Distinct small edits exercise live links and independent equal-valued fields.
        edit = {
            k: v + (i + 1) * 0.03125
            for i, (k, v) in enumerate(sorted(target["parameters"].items()))
        }
        row["edit"] = edit
        refs = [oracle(target, e) for e in ({}, edit)]
    for version in ("gen6", "gen7"):
        try:
            a = model(version).inspect(case["text"])
        except ValueError as exc:
            row[version] = dict(ok=target is None, returned=False, error=str(exc))
            continue
        exact = a["request"] == target
        passed = False
        if exact and not a["clarification"]:
            graph = compile_graph(a["request"])
            passed = all(
                compare_shapes(build(graph, e)[0], ref)["ok"]
                for e, ref in zip((None, edit), refs, strict=True)
            )
        row[version] = dict(
            ok=passed,
            returned=True,
            exact=exact,
            asked=bool(a["clarification"]),
            route=a["route"],
            request=a["request"],
        )
    return row


def run(jobs):
    tasks = list(inputs())
    with ProcessPoolExecutor(jobs, initializer=bench7.base.b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    totals = {}
    for key in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == key]
        totals[key] = dict(
            n=len(group),
            **{
                v: dict(
                    passed=sum(r[v]["ok"] for r in group),
                    returned=sum(r[v]["returned"] for r in group),
                    wrong_direct=sum(
                        r[v]["returned"] and not r[v]["ok"] and not r[v]["asked"] for r in group
                    ),
                    whole7=sum(r[v].get("route") == "whole7" for r in group),
                    explicit7=sum(r[v].get("route") == "explicit7" for r in group),
                )
                for v in ("gen6", "gen7")
            },
        )
    return dict(
        weights=bench7.weights(),
        wording_sha256=DIGEST,
        inputs_sha256=bench7.base.b.fingerprint(tasks),
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
