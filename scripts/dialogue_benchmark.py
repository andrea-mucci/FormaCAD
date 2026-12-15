"""One development-only policy lock followed by one fresh evaluation. Local inference only."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.cli import design as cli
from formacad.data import design_clauses, private_io
from formacad.eval import design_controls, design_dialogue
from formacad.inspect import design_consensus as consensus, design_language, design_review
from formacad.kernel import design
from formacad.models import design_text as text
from scripts import assembly_benchmark as assembly, design_benchmark as bench
from scripts import check_readability, train_assemblies, train_design

ARMS = (*assembly.ARMS, "consensus")
DEV = 2520
read = private_io.read_unique
digest = train_design.digest


def panel():
    return list(assembly.panel()) + [
        assembly.Case("fresh", c.family, c.group, c.text, c.target) for c in design_dialogue.cases()
    ]


def snapshot(models):
    return {str(s): digest(models / f"{s}.pt") for s in consensus.SEEDS}


def freeze(cases, models, previous):
    if (
        len(cases) != DEV + 384
        or len(set(c.text for c in cases)) != len(cases)
        or any((c.split == "fresh") != (i >= DEV) for i, c in enumerate(cases))
    ):
        raise ValueError("unexpected panel")
    modules = (
        assembly,
        bench,
        train_design,
        train_assemblies,
        design_clauses,
        design_dialogue,
        design_controls,
        text,
        design_review,
        design_language,
        consensus,
        cli,
        design,
        assembly.design_diverse,
        assembly.design_variation,
        assembly.design_requests,
        assembly.design_schema,
        assembly.design_checks,
        assembly.design_blind,
        assembly.design_cases,
        assembly.design_challenge,
        assembly.program,
        assembly.deadline,
    )
    inputs = [
        [c.split, c.family, c.issue, c.text, c.target.to_dict() if c.target else None]
        for c in cases
    ]
    return dict(
        panel=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        source={m.__name__: digest(Path(m.__file__)) for m in modules},
        study=digest(Path(__file__)),
        development=DEV,
        prior=[digest(previous / f"{s}.pt") for s in train_assemblies.SEEDS],
        releases=[digest(p / "release.json") for p in (previous, models)],
        draws=bench.DRAWS,
        seeds=list(consensus.SEEDS),
        levels=list(consensus.LEVELS),
    )


def queries(cases, clauses=True):
    return [text.parse(c.text, clauses=clauses, limit=text.INFERENCE_LIMIT) for c in cases]


def controls(cases, prior, receipt):
    items, encoded, regenerated = train_assemblies.release(clauses=True)
    if regenerated != receipt:
        raise ValueError("changed synthetic release")
    texts = {c.text for c in cases}
    targets = {assembly._identifier(c.target) for c in cases if c.target}
    for item in items:
        if item.text in texts or assembly._identifier(item.target) in targets:
            raise ValueError("training overlap")
        if item.target:
            design.validate(item.target)
    current = queries(cases)
    earlier = queries(cases, False)
    fixed = text.Proposal(next(item.target for item in items if item.target), "draft")
    matches = design_controls.retrieve(items, encoded, current)
    result = []
    for c, q, old, (near, aligned) in zip(cases, current, earlier, matches, strict=True):
        row = dict(
            split=c.split,
            family=c.family,
            issue=c.issue,
            prior_tokens=len(old.tokens),
            prior_unknown=sum(t not in prior["vocab"] for t in old.tokens),
            tokens=len(q.tokens),
            unknown=sum(t not in receipt["vocab"] for t in q.tokens),
        )
        methods = (fixed, near, aligned, design_controls.parse(q, extended=True))
        for name, proposal in zip(bench.CONTROLS, methods, strict=True):
            row[name] = [bench.grade(proposal, c.target)]
        result.append(row)
    return result


def infer(cases, records, models, vocabulary, *, clauses):
    key, checked = ("network", "review") if clauses else ("previous", "previous_review")
    parsed = queries(cases, clauses)
    proposed = [[] for _ in cases]
    for model in models:
        for i in range(0, len(parsed), 48):
            check_readability.cool()
            for batch_index, p in enumerate(text.predict(model, vocabulary, parsed[i : i + 48]), i):
                proposed[batch_index].append(p)
        print(key, len(parsed), "attempted", flush=True)
    eligible = []
    for c, row, q, trio in zip(cases, records, parsed, proposed, strict=True):
        row[key] = [bench.grade(p, c.target) for p in trio]
        if clauses:
            selected = [consensus.guard(q, p, vocabulary) for p in trio]
            eligible.append([consensus.guard(q, p, vocabulary, threshold=0) for p in trio])
        else:
            selected = [
                cli.confirm_intent(q, design_review.guard(q, p, vocabulary, extended=True))
                for p in trio
            ]
        row[checked] = [bench.grade(p, c.target) for p in selected]
    return eligible


def calibrate(cases, eligible):
    if len(cases) != DEV or any(c.split == "fresh" for c in cases):
        raise ValueError("calibration is restricted to the complete development panel")
    options = []
    for votes in (2, 3):
        for threshold in consensus.LEVELS:
            decisions = [
                consensus.vote(trio, votes=votes, threshold=threshold).program for trio in eligible
            ]
            wrong = sum(
                p is not None and p != c.target for c, p in zip(cases, decisions, strict=True)
            )
            if not wrong:
                options.append((sum(p is not None for p in decisions), votes, threshold))
    _, votes, threshold = max(options, default=(0, 3, 1.01))
    return dict(votes=votes, threshold=threshold)


def summarize(cases, records):
    groups = defaultdict(list)
    for c, r in zip(cases, records, strict=True):
        if c.split == "fresh":
            groups["complete" if c.target else "negative"].append((c, r))
            groups[c.family if c.target else "ask_" + c.issue].append((c, r))
        else:
            groups["dev_" + c.split].append((c, r))
            groups["dev_complete" if c.target else "dev_negative"].append((c, r))
    rng = np.random.default_rng(6700)
    result = {}
    for label, group in groups.items():
        stats = {arm: assembly.metrics(group, arm) for arm in ARMS}
        comparisons = {}
        if label in {"complete", "negative", "plate", "ring", "planter", "shaft"}:
            for new, old in (
                ("network", "previous"),
                ("review", "previous_review"),
                ("consensus", "previous_review"),
                ("consensus", "transfer"),
            ):
                diffs = [
                    sum(d["exact"] for d in r[new]) / len(r[new])
                    - sum(d["exact"] for d in r[old]) / len(r[old])
                    for _, r in group
                ]
                comparisons[new + "-" + old] = dict(
                    delta=float(np.mean(diffs)), ci=bench.interval(diffs, rng)
                )
        result[label] = dict(
            attempts=len(group),
            arms=stats,
            comparisons=comparisons,
            **{
                k: sum(r[k] for _, r in group)
                for k in ("tokens", "unknown", "prior_tokens", "prior_unknown")
            },
        )
    for arm in ARMS:
        result["complete"]["arms"][arm]["pairs"] = sum(
            a["exact"] and b["exact"]
            for ((yes, x), (no, y)) in zip(groups["complete"], groups["negative"], strict=True)
            for a, b in zip(x[arm], y[arm], strict=True)
        )
    return result


def write_once(path, value, verify):
    if verify:
        if read(path) != value:
            raise ValueError("different saved record")
    else:
        with path.open("x") as stream:
            json.dump(value, stream, allow_nan=False)


def run(previous, models, root, *, prepare=False, verify=False):
    cases = panel()
    plan = freeze(cases, models, previous)
    if prepare:
        private_io.private_output(root)
    write_once(root / "protocol.json", plan, not prepare)
    prior, receipt = (read(p / "release.json") for p in (previous, models))
    baseline = root / "controls.json"
    if prepare or verify:
        rows = controls(cases, prior, receipt)
        print("Controls and training split checked", flush=True)
        previous_models = train_design.verify(
            previous, prior, seeds=train_assemblies.SEEDS, extended=True
        )
        infer(cases, rows, previous_models, prior["vocab"], clauses=False)
        # Reuse the same native checker on supplied drawings including model misses.
        drawings = assembly.drawings(
            [assembly.Case(c.family, c.family, c.issue, c.text, c.target) for c in cases[DEV:]],
            root,
        )
        for i, outcome in drawings.items():
            rows[DEV + int(i)]["drawing"] = outcome
        write_once(baseline, rows, verify)
        write_once(root / "controls.sha256", digest(baseline), verify)
        if prepare:
            return
    else:
        rows = read(baseline)
    if read(root / "controls.sha256") != digest(baseline) or len(rows) != len(cases):
        raise ValueError("control record changed")
    hashes = snapshot(models)
    write_once(root / "snapshot.json", hashes, verify)
    loaded = train_design.verify(models, receipt, seeds=consensus.SEEDS, extended=True)
    good = infer(cases[:DEV], rows[:DEV], loaded, receipt["vocab"], clauses=True)
    policy = calibrate(cases[:DEV], good)
    write_once(root / "review.json", dict(**policy, checkpoints=hashes), verify)
    print("Development decision locked", policy, flush=True)
    good.extend(infer(cases[DEV:], rows[DEV:], loaded, receipt["vocab"], clauses=True))
    for c, row, trio in zip(cases, rows, good, strict=True):
        row["consensus"] = [bench.grade(consensus.vote(trio, **policy), c.target)]
    if snapshot(models) != hashes or freeze(cases, models, previous) != plan:
        raise ValueError("study changed")
    summary = summarize(cases, rows)
    private_io.study_results(root, rows, summary, verify=verify)
    print("Scored", len(rows), "requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "output"):
        parser.add_argument(key, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "score", "verify"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(args.previous, args.models, args.output, prepare=args.prepare, verify=args.verify)


if __name__ == "__main__":
    main()
