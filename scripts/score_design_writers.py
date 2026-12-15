"""Private evaluation only. Never persist free text, writer-level results or identifiers."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import private_io
from formacad.eval import design_controls
from formacad.inspect import (
    design_binding_review,
    design_consensus as consensus,
    design_language,
    design_review,
)
from formacad.models import design_text as text
from scripts import check_readability, design_writers, train_assemblies, train_design

METHODS = (
    "constant",
    "nearest",
    "transfer",
    "parser",
    "previous",
    "network",
    "previous_review",
    "review",
    "consensus",
)
BINDING_METHODS = (*METHODS, "previous_consensus")
TRIPLES = frozenset(("previous", "network", "previous_review", "review"))


def _parse(prompt, clauses, *, bindings=False):
    try:
        return text.parse(prompt, clauses=clauses, bindings=bindings, limit=text.INFERENCE_LIMIT)
    except ValueError:
        return None


def _calibrated(root, receipt, *, bindings=False):
    """Bind the vote to the same three versioned checkpoints as individual review."""
    models, vocab, policy = (
        consensus.load(root, bindings=True) if bindings else consensus.load(root)
    )
    if vocab != receipt["vocab"]:
        raise ValueError("unmatched release")
    seeds = consensus.BINDING_SEEDS if bindings else consensus.SEEDS
    train_design.verify(root, receipt, seeds=seeds, extended=True)
    return models, vocab, policy


def _receipts(models, previous, *, bindings=False):
    earlier = private_io.read_unique(previous / "release.json")
    if bindings:
        old = _calibrated(previous, earlier)
        examples, requests, receipt = train_assemblies.release(bindings=True)
    else:
        verified = train_design.verify(
            previous, earlier, seeds=train_assemblies.SEEDS, extended=True
        )
        old = verified, earlier["vocab"], None
        examples, requests, receipt = train_assemblies.release(clauses=True)
    if receipt != private_io.read_unique(models / "release.json"):
        raise ValueError("unmatched release")
    new = _calibrated(models, receipt, bindings=bindings)
    return old, new, examples, requests


def _run(pairs, previous, models, *, bindings=False):
    old, new, examples, requests = _receipts(models, previous, bindings=bindings)
    current = design_binding_review if bindings else consensus
    fixed = text.Proposal(next(e.target for e in examples if e.target), "draft")
    inputs = [q for _, q in pairs if q is not None]
    matches = iter(design_controls.retrieve(examples, requests, inputs)) if inputs else iter(())
    for prior, query in pairs:
        choices = {}
        if query is not None:
            near, aligned = next(matches)
            choices.update(
                constant=[fixed],
                nearest=[near],
                transfer=[aligned],
                parser=[design_controls.parse(query, extended=True)],
            )
        for q, (loaded, vocab, policy), reviewer, raw, checked, vote in [
            (prior, old, consensus, "previous", "previous_review", "previous_consensus"),
            (query, new, current, "network", "review", "consensus"),
        ]:
            if q is None:
                continue
            check_readability.cool()
            drafts = [text.predict(model, vocab, [q])[0] for model in loaded]
            choices[raw] = drafts
            if policy is None:  # Gen-66 had individual review only.
                choices[checked] = [
                    design_language.confirm_intent(
                        q, design_review.guard(q, p, vocab, extended=True)
                    )
                    for p in drafts
                ]
            else:
                choices[checked] = [reviewer.guard(q, p, vocab) for p in drafts]
                choices[vote] = [
                    reviewer.decide(
                        q, drafts, vocab, votes=policy["votes"], threshold=policy["threshold"]
                    )
                ]
        yield choices


def score(rows, previous, models, *, bindings=False):
    """Count rejected inputs as failures even if the answer should have been a question."""
    writer_order = tuple(dict.fromkeys(w for w, *_ in rows))
    writers = set(writer_order)
    if not writers:
        return dict(status="unmeasured", writers=0, requests=0)
    if len(writers) < 4:
        return dict(
            status="awaiting four completed forms", writers=len(writers), requests=len(rows)
        )
    vocab = [private_io.read_unique(p / "release.json")["vocab"] for p in (previous, models)]
    pairs = [
        (_parse(prompt, clauses=bindings), _parse(prompt, clauses=True, bindings=bindings))
        for _, prompt, *_ in rows
    ]
    names = BINDING_METHODS if bindings else METHODS
    rng = np.random.default_rng(67)
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    language = defaultdict(lambda: np.zeros((2, 3), dtype=int))
    for (writer, _, target, *_), queries, choices in zip(
        rows, pairs, _run(pairs, previous, models, bindings=bindings), strict=True
    ):
        group = "complete" if target else "negative"
        for i, q in enumerate(queries):
            language[group][i] += (
                [1, 0, 0]
                if q is None
                else [0, len(q.tokens), sum(t not in vocab[i] for t in q.tokens)]
            )
        for method in names:
            n = 3 if method in TRIPLES else 1
            if method in choices and len(choices[method]) != n:
                raise ValueError("incomplete prediction")
            for p in choices.get(method, [None] * n):
                returned = bool(p and p.program is not None)
                exact = bool(p and p.program == target)
                totals[group][method][writer].append(
                    (exact, returned, returned and not exact, p is None)
                )
    if bindings and set(totals) != {"complete", "negative"}:
        raise ValueError("incomplete study")
    result = dict(status="evaluation only", writers=len(writers), requests=len(rows))
    for group, methods in totals.items():
        subset = dict(
            lexicons=[
                dict(
                    vocabulary=len(vocab[i]),
                    rejected=int(bad),
                    tokens=int(count),
                    unknown=int(unknown),
                    oov=float(unknown / count) if count else None,
                )
                for i, (bad, count, unknown) in enumerate(language[group])
            ]
        )
        draws = rng.integers(len(writers), size=(2000, len(writers)))
        consensus_rates = {}
        for method, individual in methods.items():
            n = (4 if group == "complete" else 2) * (3 if method in TRIPLES else 1)
            if set(individual) != writers or any(len(x) != n for x in individual.values()):
                raise ValueError("unbalanced writer groups")
            order = writer_order if bindings else individual
            matrix = np.asarray([individual[w] for w in order], dtype=int)
            means = matrix[:, :, 0].mean(axis=1)
            if bindings and method in {"consensus", "previous_consensus"}:
                consensus_rates[method] = means
            interval = np.quantile(means[draws].mean(axis=1), [0.025, 0.975]).tolist()
            exact, returned, wrong, rejected = matrix.sum(axis=(0, 1)).tolist()
            subset[method] = dict(
                n=n * len(writers),
                exact=exact,
                returned=returned,
                wrong=wrong,
                input_errors=rejected,
                writer_interval=interval,
            )
        if bindings:
            # Both votes include every request, including tokenizer failures.
            # Pair within writer before resampling complete forms.
            delta = consensus_rates["consensus"] - consensus_rates["previous_consensus"]
            subset["paired_consensus"] = dict(
                exact_rate_change=float(delta.mean()),
                writer_interval=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            )
        result[group] = subset
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "previous", "models"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--bindings", action="store_true", help="compare calibrated Gen-67 and Gen-68 models"
    )
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        data = score(
            design_writers.load(args.study), args.previous, args.models, bindings=args.bindings
        )
    except Exception:
        parser.exit(1, "Evaluation withheld. Check the private forms and calibrated models.\n")
    print(json.dumps(data, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
