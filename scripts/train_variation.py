"""Exploratory language-only intervention with identical target graphs and schedule."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random

import torch

from formacad.data import design_requests, design_variation, private_io
from formacad.models import design_text
from scripts import train_design

PROBABILITY = 0.07


def hide(request, index):
    """Expose the unknown embedding to missing context. Never mask a supplied quantity."""
    rng = random.Random(67_000_000 + index)

    def mask(t):
        return (
            t.isalpha()
            and t not in design_text.LENGTH_UNITS | design_text.ANGLE
            and rng.random() < PROBABILITY
        )

    tokens = tuple(design_text.SPECIAL[1] if mask(t) else t for t in request.tokens)
    return design_text.Request(tokens, request.positions, request.numbers)


def release():
    examples, requests, counts = [], [], Counter()
    sha = hashlib.sha256()
    changed = masked = 0
    for i in range(train_design.COUNT):
        original = design_requests.example(i)
        item = design_variation.example(i)
        request = design_text.parse(item.text)
        if item.target != original.target or len(request.positions) != len(item.roles):
            raise ValueError(f"unpaired language intervention at index {i}")
        graph = item.target
        if graph and design_text.assemble(request, graph.ops, item.roles).program != graph:
            raise ValueError(f"role alignment at index {i}")
        changed += item.text != original.text
        counts["+".join(graph.ops) if graph else "ask"] += 1
        masked_tokens = hide(request, i).tokens
        masked += masked_tokens.count(design_text.SPECIAL[1])
        fields = [item.text, item.roles, graph.to_dict() if graph else None, masked_tokens]
        sha.update((json.dumps(fields, sort_keys=True, allow_nan=False) + "\n").encode())
        examples.append(item)
        requests.append(request)
    vocab = design_text.vocabulary(requests)
    receipt = dict(
        count=len(examples),
        counts=dict(counts),
        digest=sha.hexdigest(),
        vocab=vocab,
        length=max(len(r.tokens) for r in requests),
        changed=changed,
        masked=masked,
        probability=PROBABILITY,
    )
    return examples, requests, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--prepare", action="store_true")
    parser.add_argument("--temporary", action="store_true")
    args = parser.parse_args()
    if args.train:
        train_design.require_worker(args.temporary)
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    examples, requests, receipt = release()
    print(
        "changed",
        receipt["changed"],
        "hidden",
        receipt["masked"],
        "vocabulary",
        len(receipt["vocab"]),
        "length",
        receipt["length"],
        flush=True,
    )
    if args.verify:
        train_design.verify(args.root, receipt)
        print("Verified language checkpoints")
        return
    private_io.private_output(args.root)
    (args.root / "release.json").write_text(json.dumps(receipt))
    if args.train:
        masked = [hide(r, i) for i, r in enumerate(requests)]
        data = tuple(t.cuda() for t in train_design.tensors(examples, masked, receipt))
        for seed in train_design.SEEDS:
            train_design.train(args.root, data, receipt, seed, temporary=args.temporary)


if __name__ == "__main__":
    main()
