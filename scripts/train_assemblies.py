"""Reproduce the expanded text release locally. Fit only on a temporary RunPod GPU."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import torch

from formacad.data import design_diverse, private_io
from formacad.models import design_text
from scripts import train_design

SEEDS = (6600, 6601, 6602)
CLAUSE_SEEDS = (6700, 6701, 6702)
MASK_RATE = 0.045
INVERSE_WEIGHT = 0.4


def release(*, clauses=False):
    source = design_diverse
    if clauses:
        from formacad.data import design_clauses
        source = design_clauses
    examples, requests, counts = [], [], Counter()
    sha = hashlib.sha256()
    unique, complete = set(), set()
    for i in range(source.TRAIN_SIZE):
        item = source.example(i)
        request = design_text.parse(item.text, clauses=clauses)
        if len(request.positions) != len(item.roles):
            raise ValueError(f"number alignment at index {i}")
        graph = item.target
        if graph:
            if design_text.assemble(request, graph.ops, item.roles).program != graph:
                raise ValueError(f"copy mismatch at index {i}")
            complete.add((graph.ops, tuple(graph.values.values())))
        unique.add(item.text)
        counts["+".join(graph.ops) if graph else "ask"] += 1
        row = [item.text, item.roles, graph.to_dict() if graph else None]
        sha.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        examples.append(item)
        requests.append(request)
    receipt = dict(
        count=len(examples),
        unique=len(unique),
        complete=len(complete),
        counts=dict(counts),
        digest=sha.hexdigest(),
        vocab=design_text.vocabulary(requests),
        length=max(len(r.tokens) for r in requests),
        mask_rate=MASK_RATE,
        inverse_weight=INVERSE_WEIGHT,
    )
    if clauses:
        if len(unique) != len(examples) or len(complete) + counts["ask"] != len(examples):
            raise ValueError("duplicate training prompt or graph")
        receipt["clauses"] = True
    return examples, requests, receipt


def inverse_loss(output, roles):
    """For each present field, distinguish its source from all other numbers.

    Ignore unlabeled rows and fixed cardinalities in the target. Include the
    latter as distractors. Compute reductions in float32 even under autocast.
    """
    scores = output.roles.float()
    available = roles.ne(-100).unsqueeze(-1)
    log_prob = scores.masked_fill(~available, -1e9).log_softmax(dim=1)
    correct = log_prob.gather(2, roles.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    fields = roles.gt(0)
    return -INVERSE_WEIGHT * correct.masked_fill(~fields, 0).sum() / fields.sum().clamp_min(1)


def hide_words(words, eligible):
    return words.masked_fill(
        eligible[words] & (torch.rand(words.shape, device=words.device) < MASK_RATE), 1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "verify", "prepare"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--temporary", action="store_true")
    parser.add_argument("--clauses", action="store_true", help="Gen-67 clause-aware release")
    args = parser.parse_args()
    seeds = CLAUSE_SEEDS if args.clauses else SEEDS
    if args.train:
        train_design.require_worker(args.temporary)
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    examples, requests, receipt = release(clauses=args.clauses)
    print(
        {k: v for k, v in receipt.items() if k not in {"digest", "vocab"}},
        "vocabulary",
        len(receipt["vocab"]),
        flush=True,
    )
    if args.verify:
        train_design.verify(args.root, receipt, seeds=seeds, extended=True)
        print("Verified", len(seeds), "assembly checkpoints")
        return
    private_io.private_output(args.root)
    (args.root / "release.json").write_text(json.dumps(receipt))
    if args.train:
        data = tuple(
            t.cuda() for t in train_design.tensors(examples, requests, receipt, extended=True)
        )
        units = design_text.LENGTH_UNITS | design_text.ANGLE
        eligible = torch.tensor(
            [w.isalpha() and w not in units for w in receipt["vocab"]], device="cuda"
        )
        for seed in seeds:
            train_design.train(
                args.root,
                data,
                receipt,
                seed,
                temporary=args.temporary,
                extended=True,
                extra_loss=inverse_loss,
                corrupt=lambda words: hide_words(words, eligible),
            )


if __name__ == "__main__":
    main()
