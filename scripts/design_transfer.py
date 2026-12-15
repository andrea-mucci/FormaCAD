"""Exploratory paired language intervention. No official selection on these results."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import design_variation, private_io
from formacad.eval import design_blind, design_cases
from scripts import design_benchmark as benchmark, train_design, train_variation


def panel():
    """Fresh, separately composed panel first. Exposed controls are diagnostic only."""
    from formacad.data.design_requests import Example

    unseen = list(design_blind.samples())
    if len(unseen) != 180:
        raise ValueError("incomplete language panel")
    for i, (prompt, target) in enumerate(unseen):
        if (target is not None) != (i < 120):
            raise ValueError("unexpected review partition")
        group = "blind" if target else "negative"
        yield group, i, target.ops[0] if target else "ask", Example(prompt, target, ()), False
    for split in ("ordinary", "wording", "composition"):
        for i in range(150):
            item = design_cases.case(split, i)
            yield split, i, item.target.ops[0], item, False


def rates(samples):
    return dict(
        n=len(samples),
        exact=sum(x["exact"] for x in samples),
        returned=sum(x["returned"] for x in samples),
        wrong=sum(x["returned"] and not x["exact"] for x in samples),
    )


def results(records, size):
    groups = {}
    for split in dict.fromkeys(r["split"] for r in records):
        rows = [r for r in records if r["split"] == split]
        arms = {
            arm: rates([d for r in rows for d in benchmark.drafts(r, arm)])
            for arm in benchmark.ARMS
        }
        seeds = {
            str(seed): rates([r["seeds"][str(seed)]["network"] for r in rows])
            for seed in train_design.SEEDS
        }
        groups[split] = dict(
            vocab=size,
            unknown=sum(r["unknown"] for r in rows),
            tokens=sum(r["tokens"] for r in rows),
            arms=arms,
            seeds=seeds,
        )
    return groups


def paired(first, second):
    if [(r["split"], r["index"]) for r in first] != [(r["split"], r["index"]) for r in second]:
        raise ValueError("unpaired rows")
    rng = np.random.default_rng(6501)
    result = {}
    for split in ("blind", "negative", "ordinary", "wording", "composition"):
        diffs = []
        for left, right in zip(first, second, strict=True):
            if left["split"] != split:
                continue

            def score(row):
                return sum(d["exact"] for d in benchmark.drafts(row, "network")) / len(
                    train_design.SEEDS
                )

            diffs.append(score(right) - score(left))
        result[split] = dict(delta=float(np.mean(diffs)), interval=benchmark.interval(diffs, rng))
    return result


def seal(args, cases):
    sha = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(design_variation.__file__),
        Path(train_variation.__file__),
        Path(design_blind.__file__),
    ):
        sha.update(path.read_bytes())
    return dict(
        transfer=sha.hexdigest(),
        primary=benchmark.protocol(args.primary, cases),
        variation=benchmark.protocol(args.variation, cases),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("variation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    cases = list(panel())
    held = {item.text for _, _, _, item, _ in cases}
    lock = args.output / "protocol.json"
    plan = seal(args, cases)
    if args.verify:
        if private_io.read_unique(lock) != plan:
            raise ValueError("changed language protocol")
    else:
        private_io.private_output(args.output)
        lock.write_text(json.dumps(plan))
    records, summary = {}, {}
    for label, folder, module in (
        ("primary", args.primary, train_design),
        ("variation", args.variation, train_variation),
    ):
        examples, requests, receipt = module.release()
        if len(held) != len(cases) or held.intersection(x.text for x in examples):
            raise ValueError("overlapping descriptions")
        models = train_design.verify(folder, receipt)
        records[label] = benchmark.predictions(models, examples, requests, receipt, cases)
        summary[label] = results(records[label], len(receipt["vocab"]))
        del models, examples, requests
    summary["paired"] = paired(records["primary"], records["variation"])
    if plan != seal(args, cases):
        raise ValueError("language benchmark changed during scoring")
    private_io.study_results(args.output, records, summary, verify=args.verify)
    for label in records:
        for name, value in summary[label].items():
            print(
                label,
                name,
                value["vocab"],
                value["unknown"],
                value["tokens"],
                value["arms"]["network"],
            )


if __name__ == "__main__":
    main()
