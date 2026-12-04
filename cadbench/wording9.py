"""Compare Gen-8 and both Gen-9 modes on frozen wording, links and edited solids."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import cache
import hashlib
import json
from pathlib import Path

from . import gen8, human7_intake as keys, wording7, wording8, wording9_cases as cases
from .hybrid_native import require

DIGEST = "6290ae9f5abd2d0d21ce2bc7c9dab64a0661d4e399aa9c621c081ee0391b6032"
VERSIONS = ("gen8", "gen9", "isolated")
STYLES = ("prose", "deferred", "labelled")
base = wording8.bench7.base


def replace(text, old, new):
    require(text.count(old) == 1, "Mutation needs exactly one matching phrase")
    return text.replace(old, new)


def fresh():
    require(base.b.digest(Path(cases.__file__)) == DIGEST, "Changed Gen-9 wording probes")
    originals = {}
    for i, (size, layout, *texts) in enumerate(cases.LAYOUTS, 1):
        target = wording7.reference(layout)
        target["parameters"].update(zip(("width", "depth", "thickness"), size, strict=True))
        prefix = "Plate " + " x ".join(map(str, size)) + " mm. "
        for style, text in zip(STYLES, texts, strict=True):
            originals[i, style] = dict(
                suite="new_" + style, layout=i, text=prefix + text, request=target
            )
            yield originals[i, style]
    for i, old, new, key, source in cases.SWAPS:
        row = deepcopy(originals[i, "deferred"])
        row["request"]["relations"][key]["source"] = source
        yield row | dict(
            suite="new_swap", style="deferred", field=key, text=replace(row["text"], old, new)
        )
    for i, style, reason, old, new in cases.CONTROLS:
        text = originals[i, style]["text"]
        yield dict(
            suite="new_control",
            layout=i,
            style=style,
            reason=reason,
            text=replace(text, old, new),
            request=None,
        )


def inputs():
    yield from wording8.inputs()
    yield from fresh()


@cache
def model(version):
    if version == "gen8":
        return gen8.load()
    from . import gen9

    return gen9.load(strict=version == "isolated")


def evaluate(case):
    target = case["request"]
    edit = wording8.edits(target) if target else None
    refs = [wording8.oracle(target, e) for e in ({}, edit)] if target else None
    return (
        case
        | dict(edit=edit)
        | {v: wording8.score(model(v), case["text"], target, edit, refs) for v in VERSIONS}
    )


def links(rows, v):
    """Micro-count exact named links, including target, source, scale and offset."""
    result = dict(expected=0, predicted=0, correct=0)
    for row in rows:
        if row["request"] is None:
            continue
        desired = row["request"].get("relations", {})
        answer = row[v]
        actual = (
            answer["request"].get("relations", {})
            if answer["outcome"] in ("verified", "wrong_direct")
            else {}
        )
        result["expected"] += len(desired)
        result["predicted"] += len(actual)
        result["correct"] += sum(actual.get(k) == ref for k, ref in desired.items())
    return result


def summary(rows, versions=VERSIONS):
    result = {}
    for key in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == key]
        counts = dict(n=len(group))
        for v in versions:
            outcomes = Counter(r[v]["outcome"] for r in group)
            counts[v] = dict(
                passed=sum(r[v]["ok"] for r in group),
                verified=outcomes["verified"],
                wrong_direct=outcomes["wrong_direct"],
                asked=outcomes["asked"],
                refused=outcomes["refused"],
                links=links(group, v),
                verified_routes=dict(
                    Counter(r[v]["route"] for r in group if r[v]["outcome"] == "verified")
                ),
            )
        result[key] = counts
    return result


def pairs(rows, suite):
    valid = {
        (r["layout"], r["suite"]): r for r in rows if r["suite"] in {"new_" + s for s in STYLES}
    }
    variants = [r for r in rows if r["suite"] == suite]
    result = {"n": len(variants)}
    for v in VERSIONS:
        group = [(valid[r["layout"], "new_" + r["style"]][v], r[v]) for r in variants]
        result[v] = dict(
            original_verified=sum(a["ok"] for a, b in group),
            both_passed=sum(a["ok"] and b["ok"] for a, b in group),
        )
    return result


def overlap(tasks):
    """Compare the additional requests to each public multi-feature training generator."""
    from . import model8, model8_train, model9, model9_train, whole7_data

    def topology(req):
        return keys.graph_key(req | dict(parameters=sorted(req["parameters"])))

    probes = [r for r in tasks if r["suite"].startswith("new_")]
    designs = [r["request"] for r in probes if r["request"] is not None]
    result = {}
    for name, generate in (
        ("gen7", whole7_data.training),
        ("gen8", model8_train.public_rows),
        ("gen9", model9_train.public_rows),
    ):
        rows = list(generate())
        texts = {keys.wording(r["text"]) for r in rows}
        graphs = {keys.graph_key(r["request"]) for r in rows}
        orders = {keys.order(r["request"]) for r in rows}
        structures = {topology(r["request"]) for r in rows}
        result[name] = dict(
            training_rows=len(rows),
            training_sha256=hashlib.sha256(
                "".join(
                    json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows
                ).encode()
            ).hexdigest(),
            shared_prompts=sum(keys.wording(r["text"]) in texts for r in probes),
            shared_graphs=sum(keys.graph_key(req) in graphs for req in designs),
            familiar_orders=sum(keys.order(req) in orders for req in designs),
            familiar_structures=sum(topology(req) in structures for req in designs),
        )
        if name in ("gen8", "gen9"):
            reader = {"gen8": model8, "gen9": model9}[name]
            _, vocab = reader.load()
            encoded = {token_ids(reader, vocab, row["text"]) for row in rows}
            require(None not in encoded, "Training request failed tokenization")
            ids = [token_ids(reader, vocab, row["text"]) for row in probes]
            result[name].update(
                shared_inputs=sum(x in encoded for x in ids), unencodable=ids.count(None)
            )
    return result


def token_ids(reader, vocab, text):
    try:
        return tuple(vocab.get(t.word, 1) for t in reader.scan(text))
    except ValueError:
        return None


def run(jobs):
    from . import bench9

    tasks = list(inputs())
    require(len({r["text"] for r in tasks}) == len(tasks), "Duplicate evaluation prompt")
    initial = bench9.weights()
    with ProcessPoolExecutor(jobs, initializer=base.b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    require(bench9.weights() == initial, "Changed weights during evaluation")
    prior = base.b.ROOT / "results/gen8/wording8.json"
    previous = json.loads(prior.read_text())
    old = [r for r in rows if not r["suite"].startswith("new_")]
    for before, after in zip(previous["rows"], old, strict=True):
        require(
            all(before[k] == after[k] for k in ("text", "request", "edit", "gen8")),
            "Gen-8 rerun differs",
        )
    return dict(
        weights=initial,
        wording9_sha256=DIGEST,
        gen8_comparison_sha256=base.b.digest(prior),
        inputs_sha256=base.b.fingerprint(tasks),
        fresh_overlap=overlap(tasks),
        paired_controls=pairs(rows, "new_control"),
        paired_swaps=pairs(rows, "new_swap"),
        totals=summary(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
