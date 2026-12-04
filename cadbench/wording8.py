"""Compare full and isolated Gen-8 with a fresh Gen-7 run on pinned prompts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

from . import bench7, gen7, wording7, wording8_cases as cases
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph, oracle

DIGEST = "f89c875389e9fe34fe0ee640f5134e20ddfad3dd4f3bbcd12ba1706ff46ffd9c"
VERSIONS = ("gen7", "gen8", "isolated")
STYLES = ("prose", "compact", "mixed")


def fresh():
    require(bench7.base.b.digest(Path(cases.__file__)) == DIGEST, "Changed Gen-8 wording probes")
    originals = {}
    for i, (size, layout, *texts) in enumerate(cases.LAYOUTS, 1):
        target = wording7.reference(layout)
        target["parameters"].update(zip(("width", "depth", "thickness"), size, strict=True))
        prefix = "Plate " + " x ".join(map(str, size)) + " mm. "
        for style, text in zip(STYLES, texts, strict=True):
            originals[i, style] = prefix + text
            yield dict(suite="fresh_" + style, layout=i, text=prefix + text, request=target)
    for i, style, reason, old, new in cases.CONTROLS:
        text = originals[i, style]
        require(text.count(old) == 1, "Control must modify exactly one phrase")
        yield dict(
            suite="fresh_control",
            layout=i,
            style=style,
            reason=reason,
            text=text.replace(old, new),
            request=None,
        )


def inputs():
    yield from wording7.inputs()
    yield from fresh()


@cache
def model(version):
    if version == "gen7":
        return gen7.load()
    from . import gen8

    return gen8.load(strict=version == "isolated")


def edits(target):
    # Perturb even equal-valued independent drivers by distinct amounts.
    return {
        k: v + (i + 1) * 0.03125 for i, (k, v) in enumerate(sorted(target["parameters"].items()))
    }


def score(parser, text, target, edit, refs):
    try:
        a = parser.inspect(text)
    except ValueError as exc:
        return dict(outcome="refused", ok=target is None, error=str(exc))
    result = dict(route=a["route"], request=a["request"])
    if a["clarification"]:
        return result | dict(outcome="asked", ok=target is None)
    exact = target is not None and a["request"] == target
    result["exact"] = exact
    if target is not None:
        graph = compile_graph(a["request"])
        result["nominal"] = compare_shapes(build(graph)[0], refs[0])["ok"]
        # A differently named graph cannot be assumed to share edit bindings.
        if exact:
            result["edited"] = compare_shapes(build(graph, edit)[0], refs[1])["ok"]
    ok = exact and result["nominal"] and result["edited"]
    return result | dict(outcome="verified" if ok else "wrong_direct", ok=ok)


def evaluate(case):
    target = case["request"]
    edit = edits(target) if target else None
    refs = [oracle(target, e) for e in ({}, edit)] if target else None
    row = case | dict(edit=edit)
    for version in VERSIONS:
        row[version] = score(model(version), case["text"], target, edit, refs)
    return row


def summary(rows):
    result = {}
    for key in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == key]
        counts = dict(n=len(group))
        for v in VERSIONS:
            outcomes = Counter(r[v]["outcome"] for r in group)
            counts[v] = dict(
                passed=sum(r[v]["ok"] for r in group),
                verified=outcomes["verified"],
                wrong_direct=outcomes["wrong_direct"],
                asked=outcomes["asked"],
                refused=outcomes["refused"],
                verified_routes=dict(
                    Counter(r[v]["route"] for r in group if r[v]["outcome"] == "verified")
                ),
            )
        result[key] = counts
    return result


def paired_controls(rows):
    # A reader that refuses every prompt blocks every control. Check whether it
    # also verified the complete description from which the control was made.
    valid = {
        (r.get("layout"), r["suite"]): r
        for r in rows
        if r["suite"].startswith("fresh_") and r["request"] is not None
    }
    controls = [r for r in rows if r["suite"] == "fresh_control"]
    result = {"n": len(controls)}
    for v in VERSIONS:
        pairs = [(valid[r["layout"], "fresh_" + r["style"]][v], r[v]) for r in controls]
        result[v] = dict(
            original_verified=sum(a["ok"] for a, b in pairs),
            both_passed=sum(a["ok"] and b["ok"] for a, b in pairs),
        )
    return result


def weights():
    from . import bench8

    return bench8.weights()


def overlap(tasks):
    """Check new probes against both public multi-feature training generators."""
    from . import human7_intake as intake, model8_train, whole7_data

    probes = [r for r in tasks if r["suite"].startswith("fresh_")]
    designs = [r["request"] for r in probes if r["request"] is not None]
    result = {}
    for name, generate in (("gen7", whole7_data.training), ("gen8", model8_train.public_rows)):
        rows = list(generate())
        texts = {intake.wording(r["text"]) for r in rows}
        graphs = {intake.graph_key(r["request"]) for r in rows}
        orders = {intake.order(r["request"]) for r in rows}
        result[name] = dict(
            training_rows=len(rows),
            training_sha256=hashlib.sha256(
                "".join(
                    json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows
                ).encode()
            ).hexdigest(),
            shared_prompts=sum(intake.wording(r["text"]) in texts for r in probes),
            shared_graphs=sum(intake.graph_key(req) in graphs for req in designs),
            familiar_orders=sum(intake.order(req) in orders for req in designs),
        )
    return result


def run(jobs):
    tasks = list(inputs())
    require(len({r["text"] for r in tasks}) == len(tasks), "Duplicate evaluation prompt")
    initial = weights()
    with ProcessPoolExecutor(jobs, initializer=bench7.base.b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    require(weights() == initial, "Changed weights during evaluation")
    return dict(
        weights=initial,
        wording7_sha256=wording7.DIGEST,
        wording8_sha256=DIGEST,
        inputs_sha256=bench7.base.b.fingerprint(tasks),
        fresh_overlap=overlap(tasks),
        paired_controls=paired_controls(rows),
        totals=summary(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
