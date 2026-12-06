"""Generate noisy unordered wall series and verify independent native reconstruction."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
import os
from pathlib import Path
import random

from . import mechanical41 as m, mechanical41_step as step, native34, tools34


# Split by reflection pattern, child type and central cut before sampling dimensions.
FAMILIES = dict(
    train=[
        ("x", "boss_hole", "hole"),
        ("y", "boss_pocket", "hole"),
        ("both", "boss_hole", "pocket"),
        ("x", "boss_pocket", "pocket"),
    ],
    test=[
        ("both", "boss_pocket", "hole"),
        ("y", "boss_hole", "pocket"),
        ("x", "boss_hole", "pocket"),
        ("both", "boss_pocket", "pocket"),
    ],
)


def example(split, i):
    mirror, child, central = FAMILIES[split][i % 4]
    rng = random.Random(f"mechanical41/{split}/{i}")
    p = dict(
        width=rng.randint(155, 205),
        depth=rng.randint(108, 142),
        thickness=rng.randint(10, 17),
        gauge=rng.randint(5, 8),
        rise=rng.randint(6, 10),
        margin=rng.randint(22, 30),
    )

    def link(offset, **terms):
        values = [dict(source=k, scale=v) for k, v in terms.items()]
        return dict(offset=offset, **(values[0] if len(values) == 1 else dict(terms=values)))

    links = dict(
        edge=link(rng.randint(-1, 2), margin=1, gauge=0.25),
        row=link(rng.randint(0, 3), depth=rng.choice([0.25, 0.3125])),
        outer=link(19, gauge=1.5),
        offset_x=link(0, gauge=rng.choice([0.25, 0.375, -0.25])),
        offset_y=link(-1, rise=0.125),
        small=link(1, gauge=0.625),
        middle=link(3, gauge=0.75),
        rail=link(-4, width=0.125),
    )
    if "pocket" in (central, child.removeprefix("boss_")):
        links["drop"] = link(1, thickness=0.25)
    common = dict(x_from="center", y_from="center", mirror="none")
    features = [
        dict(
            kind="boss",
            x="edge",
            x_from=rng.choice(["left", "right"]),
            y="row",
            y_from="center",
            mirror=mirror,
            diameter="outer",
            height="rise",
        ),
        dict(
            kind=child,
            parent=1,
            x="offset_x",
            y="offset_y",
            diameter="small",
            **common,
            **(dict(recess="drop") if child == "boss_pocket" else {}),
        ),
        dict(
            kind=central,
            x="rail",
            y=0,
            x_from="center",
            y_from="center",
            mirror="x",
            diameter="middle",
            **(dict(recess="drop") if central == "pocket" else {}),
        ),
    ]
    if (i // 2) % 2:
        # A second, unmirrored parent tests assignment among separate boss groups.
        links["south"] = link(-2, depth=-0.25)
        features.extend(
            [
                dict(kind="boss", x=0, y="south", diameter="outer", height="rise", **common),
                dict(
                    kind="boss_hole",
                    parent=4,
                    x="offset_y",
                    y="offset_x",
                    diameter="small",
                    **common,
                ),
            ]
        )
    target = dict(parameters=p, relations=links, features=features)
    m.geo.compile_graph(target)
    probes = [p] + [p | {k: p[k] + delta} for k in sorted(p) for delta in (-1, 1)]
    edits = [
        dict(width=p["width"] + 9, depth=p["depth"] + 4),
        dict(gauge=p["gauge"] + 0.5, rise=p["rise"] + 1),
        dict(margin=p["margin"] - 2, thickness=p["thickness"] + 1),
    ]
    states = []
    for q in probes:
        walls = m.walls(target, q)
        rng.shuffle(walls)
        for w in walls:
            for k in m.FIELDS:
                w[k] += rng.uniform(-0.001, 0.001)
        states.append(dict(parameters=q, walls=walls))
    return dict(
        split=split,
        index=i,
        family=[mirror, child, central],
        target=target,
        edits=edits,
        measurements=dict(schema=m.SCHEMA, tolerance_mm=0.001, travel_mm=2.0, states=states),
    )


def unrestricted(data, changes):
    """OLS with the same correspondence but no quantized coefficient prior."""
    states = data["states"]
    base = states[0]["walls"]
    names = sorted(states[0]["parameters"])
    x = np.array([[1, *[s["parameters"][k] for k in names]] for s in states])
    y = np.array(
        [
            [w[k] for w in m.align(base, s["walls"], data["travel_mm"]) for k in m.FIELDS]
            for s in states
        ]
    )
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    for edit in changes:
        p = states[0]["parameters"] | edit
        result = np.array([1, *[p[k] for k in names]]) @ w
        yield [
            dict(outside=b["outside"], **dict(zip(m.FIELDS, v, strict=True)))
            for b, v in zip(base, result.reshape(len(base), -1), strict=True)
        ]


def evaluate(row):
    data = row["measurements"]
    pred, review = m.recover(data)
    target = row["target"]

    drift = []
    for edit in row["edits"]:
        changed = m.rec.edit(pred, edit)
        drift.append(m.discrepancy(m.walls(target, edit), m.walls(changed, {})))
    ols = [
        m.discrepancy(m.walls(target, e), v)
        for e, v in zip(row["edits"], unrestricted(data, row["edits"]), strict=True)
    ]
    # Fixed placement control keeps all non-stock design inputs at the original state.
    fixed = [m.discrepancy(m.walls(target, e), m.walls(pred, {})) for e in row["edits"]]
    blocked = []
    for fault in ("missing", "ambiguous", "inconsistent", "rank", "out_of_range"):
        bad = deepcopy(data)
        states = bad["states"]
        if fault == "missing":
            states[1]["walls"].pop()
        if fault == "ambiguous":
            bad["travel_mm"] = 500
        if fault == "inconsistent":
            states[-1]["walls"][0]["diameter"] += 0.05
        if fault == "rank":
            bad["states"] = [states[0]] * len(states)
        if fault == "out_of_range":
            bad["travel_mm"] = 0.01
        try:
            m.recover(bad)
        except ValueError:
            blocked.append(fault)
    return dict(review=review, held_out_mm=drift, frozen_mm=fixed, ols_mm=ols, blocked=blocked)


def live(job):
    row, root = job
    folder = root / f"{row['split']}-{row['index']}"
    folder.mkdir()
    target = row["target"]
    params = [s["parameters"] for s in row["measurements"]["states"]]
    paths = []
    for j, p in enumerate(params):
        path = folder / f"probe-{j}.step"
        m.geo.oracle(target, p).exportStep(str(path))
        paths.append(path)
    tools34.save(
        folder / "series.json",
        dict(
            tolerance_mm=0.00001,
            travel_mm=2,
            states=[dict(parameters=p, file=f.name) for f, p in zip(paths, params, strict=True)],
        ),
    )
    recovered = step.extract(paths, params, 0.00001, 2, folder / "recovered")
    request = recovered["request"]
    request["edits"] = row["edits"]
    trace = native34.execute(request, folder / "native")
    m.require(trace["accepted"], f"native replay failed in {folder.name}")
    event = trace["attempts"][0]
    checks = []
    for result, change in zip(event["inspection"]["checks"], [{}, *row["edits"]], strict=True):
        path = folder / "native" / trace["accepted"] / result["step"]
        solid = step.read(path)
        comparison = m.geo.compare_shapes(m.geo.oracle(target, change), solid)
        err = m.discrepancy(m.walls(target, change), step.measure(solid)["walls"])
        m.require(comparison["ok"] and err <= 0.00001, "native mismatch")
        checks.append(
            dict(
                max_error_mm=err,
                relative_difference=comparison["relative_difference"],
                sha256=tools34.digest(path),
            )
        )
    return dict(
        case=folder.name,
        inputs=len(paths),
        checks=checks,
        trace=tools34.digest(folder / "native/trace.json"),
    )


def run(output, train, test, live_count, jobs):
    m.require(
        1 <= train <= 4096
        and 1 <= test <= 4096
        and 0 <= live_count <= min(train, test)
        and jobs in (1, 2),
        "invalid sizes",
    )
    output.mkdir(mode=0o700, parents=True)
    rows = {k: [example(k, i) for i in range(n)] for k, n in (("train", train), ("test", test))}
    signatures = [tools34.encode(r["target"]) for group in rows.values() for r in group]
    m.require(
        len(set(signatures)) == len(signatures)
        and not set(FAMILIES["train"]) & set(FAMILIES["test"]),
        "overlapping designs",
    )
    result = dict(private=True)
    for k, group in rows.items():
        path = output / (k + ".jsonl")
        with path.open("x") as f:
            for r in group:
                f.write(tools34.encode(r) + "\n")
        result[k] = dict(
            designs=len(group),
            states=sum(len(r["measurements"]["states"]) for r in group),
            sha256=tools34.digest(path),
        )
    tools34.save(output / "example.json", rows["test"][0]["measurements"])
    with ProcessPoolExecutor(jobs) as pool:
        tasks = [(r, output) for group in rows.values() for r in group[:live_count]]
        native = [pool.submit(live, t) for t in tasks]
        scores = [evaluate(r) for r in rows["test"]]
        tools34.save(output / "scores.json", scores)
        summary = dict(
            edits=sum(len(r["held_out_mm"]) for r in scores),
            ols_at_001=sum(x <= 0.001 for r in scores for x in r["ols_mm"]),
            ols_at_01=sum(x <= 0.01 for r in scores for x in r["ols_mm"]),
            ols_max_mm=max(max(r["ols_mm"]) for r in scores),
            recovered=sum(x <= 0.01 for r in scores for x in r["held_out_mm"]),
            frozen=sum(x <= 0.01 for r in scores for x in r["frozen_mm"]),
            max_error_mm=max(max(r["held_out_mm"]) for r in scores),
            blocked=sum(len(r["blocked"]) for r in scores),
            attached=sum(r["review"]["attached"] for r in scores),
            mirrored=sum(r["review"]["mirrored"] for r in scores),
        )
        print(summary, flush=True)
        result["evaluation"] = summary
        cases = []
        for future in native:
            cases.append(future.result())
            print(cases[-1]["case"], flush=True)
    tools34.save(output / "native.json", cases)
    result["native"] = dict(
        designs=len(cases),
        probes=sum(r["inputs"] for r in cases),
        states=sum(len(r["checks"]) for r in cases),
        max_error_mm=max((s["max_error_mm"] for r in cases for s in r["checks"]), default=None),
    )
    tools34.save(output / "summary.json", result)
    return result


def read(path):
    return json.loads(path.read_text())


def verified(root):
    """Replay split membership and local provenance before using generated training rows."""
    summary = read(root / "summary.json")
    m.require(summary["private"] is True, "expected local study")
    groups = {}
    seen = set()
    for split in ("train", "test"):
        path = root / (split + ".jsonl")
        m.require(tools34.digest(path) == summary[split]["sha256"], "changed partition")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        m.require(len(rows) == summary[split]["designs"] > 0, "missing designs")
        for i, row in enumerate(rows):
            m.require(row == example(split, i), "wrong partition or changed example")
            req = row["target"]
            key = tools34.encode(
                [
                    [req["parameters"][k] for k in ("width", "depth", "thickness")],
                    sorted(tuple(w[k] for k in ("outside", *m.FIELDS)) for w in m.walls(req, {})),
                ]
            )
            m.require(key not in seen, "duplicate nominal geometry")
            seen.add(key)
        groups[split] = rows
    cases = read(root / "native.json")
    count = summary["native"]["designs"]
    m.require(len(cases) == count and count % 2 == 0, "unexpected native cohort")
    expected = [row for split in ("train", "test") for row in groups[split][: count // 2]]
    artifacts = 0
    for row, case in zip(expected, cases, strict=True):
        name = f"{row['split']}-{row['index']}"
        m.require(case["case"] == name, "wrong native order")
        folder = root / name
        review = read(folder / "recovered/review.json")
        series = read(folder / "series.json")
        probes = [s["parameters"] for s in row["measurements"]["states"]]
        m.require(
            series["states"]
            == [dict(parameters=p, file=f"probe-{i}.step") for i, p in enumerate(probes)]
            and case["inputs"] == len(probes)
            and review["inputs"]
            == [tools34.digest(folder / f"probe-{i}.step") for i in range(len(probes))],
            "changed STEP inputs",
        )
        request = m.recover(read(folder / "recovered/measurements.json"))[0]
        m.require(request == read(folder / "recovered/request.json"), "changed recovered graph")
        path = folder / "native/trace.json"
        trace = read(path)
        m.require(
            case["trace"] == tools34.digest(path)
            and trace["accepted"] == "attempt-1/native"
            and trace["target"] == dict(request, edits=row["edits"]),
            "changed native trace",
        )
        (event,) = trace["attempts"]
        outputs = ["part.step", *[f"edit-{i}.step" for i in range(len(row["edits"]))]]
        names = ["part.py", "part.FCStd", "design.json", "result.json", *outputs]
        hashes = {
            "native/" + k: tools34.digest(folder / "native/attempt-1/native" / k) for k in names
        }
        m.require(
            event["artifacts"] == hashes
            and [r["sha256"] for r in case["checks"]] == [hashes["native/" + k] for k in outputs],
            "changed native artifacts",
        )
        artifacts += len(hashes)
    return groups["train"], dict(designs=len(seen), native=count, artifacts=artifacts)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    for k, n in dict(train=288, test=72, live_count=4, jobs=2).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=n)
    p.add_argument("--verify-only", action="store_true")
    args = vars(p.parse_args())
    print(verified(args["output"])[1] if args.pop("verify_only") else run(**args))
