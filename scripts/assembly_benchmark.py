"""Local only. Compare two text models under an identical source-graph criterion."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import (
    design_diverse,
    design_requests,
    design_schema,
    design_variation,
    private_io,
)
from formacad.eval import design_blind, design_cases, design_challenge, design_controls
from formacad.inspect import design_checks, design_language, design_review
from formacad.kernel import deadline, design, program
from formacad.models import design_text
from scripts import check_readability, design_benchmark as benchmark, train_design, train_assemblies

ARMS = (*benchmark.CONTROLS, "previous", "previous_review", "network", "review")
NEW = ("plate", "ring", "planter", "shaft", "axis", "clarify")


@dataclass(frozen=True)
class Case:
    split: str
    family: str
    issue: str
    text: str
    target: design_schema.Program | None


def panel():
    for item in design_challenge.cases():
        split = item.family if item.group == "positive" else "axis" if item.target else "clarify"
        yield Case(split, item.family, item.group, item.text, item.target)
    for prompt, target in design_blind.samples():
        yield Case(
            "transfer" if target else "ask", target.ops[0] if target else "", "", prompt, target
        )
    for split, _, family, item, _ in benchmark.panel():
        yield Case(split, family, "", item.text, item.target)


def _identifier(target):
    if target is None:
        return None
    values = dict(target.values)
    if "plate" in target.ops:
        values["length"], values["width"] = sorted([values["length"], values["width"]])
    return target.ops, tuple(values.items())


def freeze(cases, receipt, previous):
    if len(cases) != 2520 or len({c.text for c in cases}) != len(cases):
        raise ValueError("incomplete or duplicated evaluation")
    targets = [
        [c.split, c.family, c.issue, c.text, c.target.to_dict() if c.target else None]
        for c in cases
    ]
    modules = (
        train_assemblies,
        train_design,
        design_diverse,
        design_schema,
        design_requests,
        design_variation,
        design_cases,
        design_blind,
        design_challenge,
        design_controls,
        design_text,
        design_review,
        design_language,
        design_checks,
        design,
        deadline,
        program,
        benchmark,
    )
    digest = train_design.digest
    return dict(
        panel=hashlib.sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest(),
        source={m.__name__: digest(Path(m.__file__)) for m in modules},
        study=digest(Path(__file__)),
        threshold=design_review.MINIMUM,
        draws=benchmark.DRAWS,
        training=digest(receipt / "release.json"),
        previous=digest(previous / "release.json"),
        prior_models=[digest(previous / f"{s}.pt") for s in train_design.SEEDS],
        seeds=list(train_assemblies.SEEDS),
    )


def drawings(cases, folder):
    """Test the compiler on supplied drawings including those that every model misses."""
    evidence = {}
    for i, c in enumerate(cases):
        if c.split not in NEW or not c.target:
            continue
        check_readability.cool()
        try:
            row = deadline.bounded(45, design_review.revision, c.target, c.target, folder)
        except (RuntimeError, TimeoutError) as error:
            row = dict(direct=False, edited=False, failure=type(error).__name__)
        evidence[str(i)] = row
        if len(evidence) % 30 == 0:
            print("Checked drawings", len(evidence), flush=True)
    return evidence


def apply(models, vocab, cases, queries, records, *, extended):
    name, guard = ("network", "review") if extended else ("previous", "previous_review")
    for model in models:
        if model.extended != extended:
            raise ValueError("wrong checkpoint generation")
        for start in range(0, len(queries), 48):
            check_readability.cool()
            batch = queries[start : start + 48]
            for i, proposal in enumerate(design_text.predict(model, vocab, batch), start):
                final = design_review.guard(queries[i], proposal, vocab, extended=extended)
                row = records[i]
                row[name].append(benchmark.grade(proposal, cases[i].target))
                row[guard].append(benchmark.grade(final, cases[i].target))
                if extended:
                    test = design_review.guard(
                        queries[i], proposal, vocab, extended=True, threshold=0
                    )
                    row["eligible"].append(test.program is not None)
        print("Predicted", name, len(queries), flush=True)


def controls(cases, queries, training, requests, receipt, previous):
    graphs = {_identifier(c.target) for c in cases if c.target}
    texts = {c.text for c in cases}
    for x in training:
        if x.text in texts or _identifier(x.target) in graphs:
            raise ValueError("shared text or graph")
        if x.target:
            design.validate(x.target)
    base = design_text.Proposal(next(x.target for x in training if x.target), "draft")
    earlier = private_io.read_unique(previous / "release.json")
    records = []
    matches = design_controls.retrieve(training, requests, queries)
    for c, q, (near, aligned) in zip(cases, queries, matches, strict=True):
        arms = [base, near, aligned, design_controls.parse(q, extended=True)]
        row = {
            name: [benchmark.grade(d, c.target)]
            for name, d in zip(benchmark.CONTROLS, arms, strict=True)
        }
        row.update(
            split=c.split,
            family=c.family,
            issue=c.issue,
            tokens=len(q.tokens),
            eligible=[],
            unknown=sum(t not in receipt["vocab"] for t in q.tokens),
            prior_unknown=sum(t not in earlier["vocab"] for t in q.tokens),
            previous=[],
            previous_review=[],
            network=[],
            review=[],
        )
        records.append(row)
    print("Completed deterministic controls", flush=True)
    models = train_design.verify(previous, earlier)
    apply(models, earlier["vocab"], cases, queries, records, extended=False)
    return records


def metrics(group, arm):
    attempts = [d for _, r in group for d in r[arm]]
    num = len(group[0][1][arm])
    fields = {}
    swaps = native = edited = 0
    for c, r in group:
        if c.target is None:
            continue
        if "drawing" in r:
            native += num
            edited += sum(d["exact"] and r["drawing"]["edited"] for d in r[arm])
        for d in r[arm]:
            predicted = d["draft"]["values"] if d["operations"] else {}
            for key, value in c.target.values.items():
                counts = fields.setdefault(key, dict(n=0, bound=0, exact=0, absolute=0.0))
                counts["n"] += 1
                if key in predicted:
                    counts["bound"] += 1
                    counts["absolute"] += abs(value - predicted[key])
                    counts["exact"] += int(predicted[key] == value)
            if (
                c.family == "plate"
                and predicted
                and c.target.values["length"] != c.target.values["width"]
            ):
                swaps += (predicted["length"], predicted["width"]) == (
                    c.target.values["width"],
                    c.target.values["length"],
                )
    return dict(
        n=len(attempts),
        exact=sum(d["exact"] for d in attempts),
        returned=sum(d["returned"] for d in attempts),
        wrong=sum(d["returned"] and not d["exact"] for d in attempts),
        by_seed=[sum(r[arm][i]["exact"] for _, r in group) for i in range(num)],
        structure=sum(d["operations"] for d in attempts),
        swaps=swaps,
        fields=fields,
        native=native,
        edited=edited,
    )


def summarize(cases, records):
    pairs = list(zip(cases, records, strict=True))
    rng = np.random.default_rng(6600)
    groups = {
        name: [p for p in pairs if p[0].split == name]
        for name in dict.fromkeys(c.split for c in cases)
    }
    groups["shared"] = [p for p in pairs if p[0].split in NEW[:3]]
    groups["complete"] = [p for p in pairs if p[0].split in NEW and p[0].target]
    for reason in dict.fromkeys(c.issue for c in cases if c.split == "clarify"):
        groups["ask_" + reason] = [p for p in groups["clarify"] if p[0].issue == reason]
    result = {}
    for key, group in groups.items():
        stats = {arm: metrics(group, arm) for arm in ARMS}
        risk = []
        for threshold in benchmark.THRESHOLDS:
            eligible = [
                d
                for _, row in group
                for d, ok in zip(row["network"], row["eligible"], strict=True)
                if ok and d["confidence"] >= threshold
            ]
            risk.append([threshold, len(eligible), sum(not d["exact"] for d in eligible)])
        comparisons = {}
        for new, old in (
            ("network", "previous"),
            ("review", "previous_review"),
            ("network", "transfer"),
        ):

            def rate(row, arm):
                return sum(d["exact"] for d in row[arm]) / len(row[arm])

            # Treat the two axis readings as one cluster.
            diffs = [rate(r, new) - rate(r, old) for _, r in group]
            if key == "axis":
                diffs = np.asarray(diffs).reshape(-1, 2).mean(axis=1)
            if key != "complete":
                comparisons[new + "-" + old] = dict(
                    delta=float(np.mean(diffs)), ci=benchmark.interval(diffs, rng)
                )
        result[key] = dict(
            attempts=len(group),
            tokens=sum(r["tokens"] for _, r in group),
            prior_unknown=sum(r["prior_unknown"] for _, r in group),
            unknown=sum(r["unknown"] for _, r in group),
            arms=stats,
            risk=risk,
            comparisons=comparisons,
            drawings=Counter(
                "edited" if r["drawing"]["edited"] else "failed" for _, r in group if "drawing" in r
            ),
        )
    for arm in ARMS:
        rows = [r[arm] for _, r in groups["axis"]]
        result["axis"]["arms"][arm]["pairs"] = sum(
            x["exact"] and y["exact"]
            for i in range(0, len(rows), 2)
            for x, y in zip(rows[i], rows[i + 1], strict=True)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Trusted Gen-65 variation directory")
    parser.add_argument(
        "models", type=Path, help="Local prepared release or verified Gen-66 directory"
    )
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("prepare", "score", "verify"):
        mode.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    cases = list(panel())
    queries = [design_text.parse(c.text, limit=design_text.INFERENCE_LIMIT) for c in cases]
    root = args.output
    lock = root / "protocol.json"
    baseline = root / "controls.json"
    models = root / "snapshot.json"
    plan = freeze(cases, args.models, args.previous)
    if args.prepare:
        private_io.private_output(root)
        lock.write_text(json.dumps(plan))
    elif private_io.read_unique(lock) != plan:
        raise ValueError("protocol mismatch")
    receipt = private_io.read_unique(args.models / "release.json")
    if args.prepare or args.verify:
        examples, requests, expected = train_assemblies.release()
        if receipt != expected:
            raise ValueError("regenerated training release differs")
        records = controls(cases, queries, examples, requests, receipt, args.previous)
        del examples, requests
        for i, outcome in drawings(cases, root).items():
            records[int(i)]["drawing"] = outcome
        if args.prepare:
            baseline.write_text(json.dumps(records, allow_nan=False))
            (root / "controls.sha256").write_text(train_design.digest(baseline))
            return
        if records != private_io.read_unique(baseline):
            raise ValueError("baseline or drawing mismatch")
    else:
        records = private_io.read_unique(baseline)
    if train_design.digest(baseline) != (root / "controls.sha256").read_text():
        raise ValueError("controls changed")
    snapshot = {
        str(s): train_design.digest(args.models / f"{s}.pt") for s in train_assemblies.SEEDS
    }
    if args.verify:
        if private_io.read_unique(models) != snapshot:
            raise ValueError("checkpoint change")
    else:
        with models.open("x") as stream:
            json.dump(snapshot, stream)
    loaded = train_design.verify(args.models, receipt, seeds=train_assemblies.SEEDS, extended=True)
    apply(loaded, receipt["vocab"], cases, queries, records, extended=True)
    results = summarize(cases, records)
    results["vocab"] = [
        len(private_io.read_unique(folder / "release.json")["vocab"])
        for folder in (args.previous, args.models)
    ]
    if freeze(cases, args.models, args.previous) != plan:
        raise ValueError("source changed")
    private_io.study_results(root, records, results, verify=args.verify)
    for key in NEW:
        subset = results[key]
        print(
            key,
            subset["attempts"],
            subset["unknown"],
            subset["tokens"],
            results["vocab"][-1],
            *(subset["arms"][arm]["by_seed"] for arm in ("network", "review")),
        )


if __name__ == "__main__":
    main()
