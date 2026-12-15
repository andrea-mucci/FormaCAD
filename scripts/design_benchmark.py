"""Private, paired text-only benchmark. Count asks, wrong drafts and native failures."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import design_requests, design_schema, private_io
from formacad.eval import design_cases, design_controls
from formacad.inspect import design_checks, design_review
from formacad.kernel import deadline, design, program
from formacad.models import design_text
from scripts import check_readability, train_design

DRAWS = 2000
THRESHOLDS = (0, 0.80, 0.95, 0.99)
PER_FAMILY = 20
SEEDS = train_design.SEEDS
CONTROLS = ("constant", "nearest", "transfer", "parser")
ARMS = (*CONTROLS, "network", "guard")


def panel():
    for split, size in design_cases.SIZES.items():
        seen = Counter()
        for i in range(size):
            item = design_cases.case(split, i)
            family = item.target.ops[0] if item.target else "ask"
            seen[family] += 1
            yield split, i, family, item, family != "ask" and seen[family] <= PER_FAMILY


def protocol(models, cases):
    digest = train_design.digest
    modules = (
        train_design,
        design_schema,
        design_requests,
        design_cases,
        design_controls,
        design_text,
        design_review,
        design_checks,
        design,
        program,
        deadline,
    )
    sha = hashlib.sha256()
    for split, i, family, row, chosen in cases:
        target = row.target.to_dict() if row.target else None
        sha.update(
            json.dumps(
                [split, i, family, row.text, target, row.roles, chosen],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        )
    return dict(
        schema="formacad.text-benchmark.v1",
        panel=sha.hexdigest(),
        source={m.__name__: digest(Path(m.__file__)) for m in modules},
        benchmark=digest(Path(__file__)),
        sizes=design_cases.SIZES,
        arms=list(ARMS),
        threshold=design_review.MINIMUM,
        draws=DRAWS,
        training=digest(models / "release.json"),
        checkpoints={str(s): digest(models / f"{s}.pt") for s in SEEDS},
    )


def grade(proposal, target):
    p = proposal.program
    return dict(
        returned=p is not None,
        exact=p == target,
        reason=proposal.reason,
        operations=bool(p and target and p.ops == target.ops),
        draft=p.to_dict() if p else None,
        confidence=proposal.confidence,
    )


def predictions(models, examples, requests, receipt, cases):
    queries = [design_text.parse(item.text) for _, _, _, item, _ in cases]
    vocab = receipt["vocab"]
    constant = design_text.Proposal(next(x.target for x in examples if x.target), "draft")
    controls = design_controls.retrieve(examples, requests, queries)
    print("Retrieval complete", flush=True)
    records = []
    for case, request, (nearest, transfer) in zip(cases, queries, controls, strict=True):
        split, index, family, item, native = case
        drafts = constant, nearest, transfer, design_controls.parse(request)
        records.append(
            dict(
                split=split,
                index=index,
                family=family,
                native=native,
                tokens=len(request.tokens),
                unknown=sum(t not in vocab for t in request.tokens),
                controls={
                    name: grade(p, item.target) for name, p in zip(CONTROLS, drafts, strict=True)
                },
                seeds={},
            )
        )
    for seed, model in zip(SEEDS, models, strict=True):
        for start in range(0, len(queries), 64):
            check_readability.cool()
            batch = queries[start : start + 64]
            raw = design_text.predict(model, vocab, batch)
            for i, proposal in enumerate(raw, start):
                target = cases[i][3].target
                guard = design_review.guard(queries[i], proposal, vocab, threshold=0)
                final = design_review.guard(queries[i], proposal, vocab)
                records[i]["seeds"][str(seed)] = dict(
                    network=grade(proposal, target),
                    guard=grade(final, target),
                    eligible=guard.program is not None,
                )
        print("Predicted", seed, len(queries), flush=True)
    return records


def drafts(record, arm):
    if arm in CONTROLS:
        return [record["controls"][arm]]
    return [record["seeds"][str(seed)][arm] for seed in SEEDS]


def geometry(cases, records, root):
    """Reuse a measured pair only for identical correct drafts on the very same request."""
    for case, record in zip(cases, records, strict=True):
        if not record["native"]:
            continue
        target = case[3].target
        selected = [d for arm in ARMS for d in drafts(record, arm) if d["exact"]]
        outcome = dict(direct=False, edited=False, failure="no-correct-draft")
        if selected:
            check_readability.cool()
            actual = design_schema.Program.from_dict(selected[0]["draft"])
            if actual != target or not all(d["draft"] == actual.to_dict() for d in selected):
                raise ValueError("mismatched drawings")
            try:
                outcome = deadline.bounded(45, design_review.revision, actual, target, root)
            except (TimeoutError, RuntimeError) as error:
                outcome = dict(direct=False, edited=False, failure=type(error).__name__)
        record["geometry"] = outcome


def interval(values, rng):
    data = np.asarray(values, dtype=float)
    samples = data[rng.integers(len(data), size=(DRAWS, len(data)))].mean(axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def summarize(records, vocab_size):
    rng = np.random.default_rng(65)
    results = {}
    for split, count in design_cases.SIZES.items():
        rows = [r for r in records if r["split"] == split]
        if [r["index"] for r in rows] != list(range(count)):
            raise ValueError("missing or reordered case")
        metrics = {}
        for arm in ARMS:
            samples = [d for r in rows for d in drafts(r, arm)]
            native = [(r["geometry"], d) for r in rows if r["native"] for d in drafts(r, arm)]
            metrics[arm] = dict(
                n=len(samples),
                exact=sum(d["exact"] for d in samples),
                structure=sum(d["operations"] for d in samples),
                returned=sum(d["returned"] for d in samples),
                wrong=sum(d["returned"] and not d["exact"] for d in samples),
                selected=len(native),
                correct=sum(d["exact"] for _, d in native),
                reopened=sum(d["exact"] and check["direct"] for check, d in native),
                edited=sum(d["exact"] and check["edited"] for check, d in native),
            )

        def paired(row):
            return sum(d["exact"] for d in drafts(row, "network")) / len(SEEDS)

        scores = [paired(r) for r in rows]
        vs_parser = [paired(r) - r["controls"]["parser"]["exact"] for r in rows]
        risk = []
        for threshold in THRESHOLDS:
            decisions = [
                d["network"]
                for r in rows
                for d in r["seeds"].values()
                if d["eligible"] and d["network"]["confidence"] >= threshold
            ]
            risk.append(
                dict(
                    threshold=threshold,
                    returned=len(decisions),
                    wrong=sum(not d["exact"] for d in decisions),
                )
            )
        results[split] = dict(
            arms=metrics,
            vocab=vocab_size,
            unknown=sum(r["unknown"] for r in rows),
            tokens=sum(r["tokens"] for r in rows),
            risk=risk,
            by_seed={
                str(seed): {
                    arm: sum(r["seeds"][str(seed)][arm]["exact"] for r in rows)
                    for arm in ("network", "guard")
                }
                for seed in SEEDS
            },
            raw_ci=interval(scores, rng),
            difference=float(np.mean(vs_parser)),
            paired_ci=interval(vs_parser, rng),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true", help="recompute all drafts and checks")
    args = parser.parse_args()
    os.umask(0o077)
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    cases = list(panel())
    lock = args.output / "protocol.json"
    plan = protocol(args.models, cases)
    if args.verify:
        if private_io.read_unique(lock) != plan:
            raise ValueError("changed protocol")
    else:
        private_io.private_output(args.output)
        lock.write_text(json.dumps(plan))
    training, requests, receipt = train_design.release()
    models = train_design.verify(args.models, receipt)
    train_texts = {x.text for x in training}
    held_texts = {row.text for _, _, _, row, _ in cases}
    if (
        len(train_texts) != len(training)
        or len(held_texts) != len(cases)
        or train_texts.intersection(held_texts)
    ):
        raise ValueError("duplicate or shared descriptions")
    records = predictions(models, training, requests, receipt, cases)
    geometry(cases, records, args.output)
    summary = summarize(records, len(receipt["vocab"]))
    if protocol(args.models, cases) != plan:
        raise ValueError("benchmark changed during scoring")
    private_io.study_results(args.output, records, summary, verify=args.verify)
    for split, row in summary.items():
        print(split, row["vocab"], row["unknown"], row["tokens"], row["by_seed"])


if __name__ == "__main__":
    main()
