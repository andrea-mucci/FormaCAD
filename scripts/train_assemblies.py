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
BINDING_SEEDS = (6800, 6801, 6802)
RELATION_SEEDS = (6900, 6901, 6902)
SCOPE_SEEDS = (7000, 7001, 7002)
GROUNDING_SEEDS = (7100, 7101, 7102)
AMENDMENT_SEEDS = (7200, 7201, 7202)
RETENTION_SEEDS = GROUNDING_SEEDS
SUBWORD_SEEDS = GROUNDING_SEEDS
FOCUS_WEIGHT = 0.15
SPAN_WEIGHT = 0.4
OWNER_WEIGHT = 0.6
ISSUE_WEIGHT = 0.5
AUX_WEIGHTS = (0.5, 0.3, 0.3)
MASK_RATE = 0.045
INVERSE_WEIGHT = 0.4


def targets(graph, missing, direction, basis):
    """Only labelled omissions and known complete requests supervise missing fields."""
    if not graph:
        return (design_text.MISSING.index(missing) if missing else -100, -100, -100)
    angle = design_text.DIRECTIONS.index(direction) if "spiral" in graph.ops else -100
    gap = -100
    if "clearance" in graph.values:
        # Legacy examples always state the compiler convention.
        conventional = "radial" if "planter" in graph.ops else "diametral"
        gap = design_text.BASES.index(basis or conventional)
    return 0, angle, gap


def release(
    *,
    clauses=False,
    bindings=False,
    supervision=None,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
    focus=None,
    control=False,
    spans=None,
):
    source = design_diverse
    labels = Counter()
    if sum((grounding, amendments, retention, subwords)) > 1:
        raise ValueError("choose a single release")
    retention |= subwords
    if control and not (grounding or amendments or retention):
        raise ValueError("control requires the grounding release")
    if retention:
        from formacad.data import design_retention

        source = design_retention
        grounding = relations = bindings = True
    elif amendments:
        from formacad.data import design_amendments

        source = design_amendments
        grounding = relations = bindings = True
    elif grounding:
        from formacad.data import design_grounding

        source = design_grounding
        relations = bindings = True
    elif scope:
        from formacad.data import design_scope

        source = design_scope
        relations = bindings = True
    elif relations:
        from formacad.data import design_relations

        source = design_relations
        bindings = True
    elif bindings:
        from formacad.data import design_bindings

        source = design_bindings
    elif clauses:
        from formacad.data import design_clauses

        source = design_clauses
    examples, requests, counts = [], [], Counter()
    sha = hashlib.sha256()
    unique, complete = set(), set()
    for i in range(source.TRAIN_SIZE):
        missing = direction = basis = None
        if relations:
            if grounding:
                item, missing, direction, basis, issue, phrases = source.annotated(i)
            else:
                item, missing, direction, basis, issue = source.annotated(i)
            labels["issue-" + (issue or "unlabelled")] += 1
        elif bindings:
            item, missing, direction, basis = source.annotated(i)
        else:
            item = source.example(i)
        # Keep every quantity. Convolution and attention already accept the
        # inference window, so train v5 at the actual maximum of this release.
        request = design_text.parse(
            item.text,
            clauses=clauses,
            bindings=bindings,
            limit=design_text.INFERENCE_LIMIT if relations else design_text.MAX_LEN,
        )
        if len(request.positions) != len(item.roles):
            raise ValueError(f"number alignment at index {i}")
        graph = item.target
        if graph:
            copied = design_text.assemble(
                request, graph.ops, item.roles, direction=direction, basis=basis
            )
            if copied.program != graph:
                raise ValueError(f"copy mismatch at index {i}")
            complete.add((graph.ops, tuple(graph.values.values())))
        unique.add(item.text)
        counts["+".join(graph.ops) if graph else "ask"] += 1
        row = [item.text, item.roles, graph.to_dict() if graph else None]
        if bindings:
            auxiliary = targets(graph, missing, direction, basis)
            if relations:
                if (issue == "complete") != bool(graph) or (issue == "omission") != bool(missing):
                    raise ValueError("inconsistent issue supervision")
                owner = design_text.owner_targets(graph.ops, item.roles) if graph else ()
                auxiliary += (design_text.ISSUES.index(issue) if issue else -100,)
                row.append(owner)
            row.append(auxiliary)
            if supervision is not None:
                supervision.append(auxiliary)
            if missing:
                labels["missing-" + missing] += 1
            if direction:
                labels[direction] += 1
            if basis:
                labels[basis] += 1
        if grounding and phrases is not None:
            if not graph or set(phrases) != set(graph.values):
                raise ValueError("incomplete field evidence")
            offsets = design_text.align_phrases(item.text, request, phrases)
            for key, (a, b) in offsets.items():
                if not a <= request.positions[item.roles.index(key)] <= b:
                    raise ValueError("phrase does not support its source role")
                labels["span-" + key] += 1
                if spans is not None:
                    spans[i, design_text.ASSEMBLY_FIELDS.index(key)] = torch.tensor([a, b])
            labels["grounded"] += 1
            row.append(offsets)
        if retention:
            bindings_at_focus = source.focus(i)
            row.append(bindings_at_focus)
            for index, role in bindings_at_focus:
                if item.roles[index] != role:
                    raise ValueError("incorrect focal measurement")
                labels["void" if role == "ignore" else "active"] += 1
                if focus is not None:
                    focus[i, request.positions[index]] = design_text.ASSEMBLY_ROLES.index(role)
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
    if bindings:
        pairs = len(examples) - counts["ask"] - len(complete)
        if len(unique) != len(examples) or pairs != (54_000 if retention or amendments else 30_000):
            raise ValueError(f"unexpected training totals, unique={len(unique)}, pairs={pairs}")
        receipt.update(bindings=True, labels=dict(labels), pairs=pairs, weights=list(AUX_WEIGHTS))
        if relations:
            receipt.update(relations=True, owner_weight=OWNER_WEIGHT, issue_weight=ISSUE_WEIGHT)
    elif clauses:
        if len(unique) != len(examples) or len(complete) + counts["ask"] != len(examples):
            raise ValueError("duplicate training prompt or graph")
        receipt["clauses"] = True
    if grounding:
        if labels["grounded"] != (56_000 if retention else 96_000 if amendments else 48_000):
            raise ValueError("incomplete span release")
        receipt.update(
            grounding=True, span_weight=0.0 if control and not retention else SPAN_WEIGHT
        )
    elif scope:
        receipt["scope"] = True
    if retention:
        if (labels["void"], labels["active"], receipt["length"], len(receipt["vocab"])) != (
            24_000,
            32_000,
            132,
            540,
        ):
            raise ValueError(
                f"unexpected fixed-capacity release {labels}, length={receipt['length']}, vocab={len(receipt['vocab'])}"
            )
        receipt.update(
            retention=True, groups=source.GROUPS, focus_weight=0.0 if control else FOCUS_WEIGHT
        )
    if subwords:
        # Keep the Gen-73 examples and role annotations. Neither arm uses
        # the additional focal loss. Both retain identical phrase supervision.
        receipt.pop("retention")
        receipt.pop("focus_weight")
        receipt.update(subwords=True, tokenizer="words" if control else "pieces")
        if not control:
            receipt["inventory"] = design_text.Pieces(
                receipt["vocab"], design_text.LENGTH_UNITS | design_text.ANGLE
            ).fingerprint
    if amendments:
        receipt.update(amendments=True, amendment_groups=source.GROUPS)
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


def binding_loss(output, roles, labels):
    loss = inverse_loss(output, roles)
    for i, (head, weight) in enumerate(
        zip((output.missing, output.direction, output.basis), AUX_WEIGHTS, strict=True)
    ):
        target = labels[:, i]
        score = torch.nn.functional.cross_entropy(head.float(), target, reduction="none")
        scale = target.ne(-100).float()
        if i == 0:
            # One labelled omission per ~20 complete rows.
            scale = scale.masked_fill(target.eq(0), 0.1)
        loss = loss + weight * (score * scale).sum() / scale.sum().clamp_min(1)
    return loss


def owner_labels(examples, requests, width):
    owners = torch.full((len(requests), width), -100, dtype=torch.long)
    for i, (item, request) in enumerate(zip(examples, requests, strict=True)):
        if item.target:
            targets = design_text.owner_targets(item.target.ops, item.roles)
            owners[i, list(request.positions)] = torch.tensor(targets)
    return owners


def relation_loss(output, roles, labels, owners):
    loss = binding_loss(output, roles, labels)
    for scores, target, weight in (
        (output.owner.flatten(0, 1), owners.flatten(), OWNER_WEIGHT),
        (output.issue, labels[:, 3], ISSUE_WEIGHT),
    ):
        ce = torch.nn.functional.cross_entropy(scores.float(), target, reduction="sum")
        loss = loss + weight * ce / target.ne(-100).sum().clamp_min(1)
    return loss


def endpoint_loss(scores, spans):
    """Cross-entropy over text positions, averaged over labelled endpoints only."""
    total = torch.nn.functional.cross_entropy(scores.float(), spans, reduction="sum")
    return total / spans.ne(-100).sum().clamp_min(1)


def grounding_loss(output, roles, labels, owners, spans):
    return relation_loss(output, roles, labels, owners) + SPAN_WEIGHT * endpoint_loss(
        output.endpoints, spans
    )


def focal_loss(scores, focus):
    """Emphasize current and void occurrences. Empty minibatches contribute zero."""
    loss = torch.nn.functional.cross_entropy(
        scores.float().flatten(0, 1), focus.flatten(), reduction="sum"
    )
    return loss / focus.ne(-100).sum().clamp_min(1)


def retention_loss(output, roles, labels, owners, spans, focus):
    return grounding_loss(output, roles, labels, owners, spans) + FOCUS_WEIGHT * focal_loss(
        output.roles, focus
    )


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
    version = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--control",
        action="store_true",
        help="use words (Gen-74), omit focal loss (Gen-73) or phrase loss (Gen-71/72)",
    )
    version.add_argument("--subwords", action="store_true", help="Gen-74 character n-grams")
    version.add_argument("--retention", action="store_true", help="Gen-73 balanced revisions")
    version.add_argument("--amendments", action="store_true", help="Gen-72 dimension changes")
    version.add_argument("--grounding", action="store_true", help="Gen-71 phrase supervision")
    version.add_argument("--scope", action="store_true", help="Gen-70 component references")
    version.add_argument("--relations", action="store_true", help="Gen-69 component owners")
    version.add_argument("--bindings", action="store_true", help="Gen-68 paired release")
    version.add_argument("--clauses", action="store_true", help="Gen-67 clause-aware release")
    args = parser.parse_args()
    seeds = CLAUSE_SEEDS if args.clauses else SEEDS
    if args.control and not (args.subwords or args.retention or args.amendments or args.grounding):
        parser.error("--control requires --grounding, --amendments, --retention or --subwords")
    args.relations |= (
        args.subwords or args.scope or args.grounding or args.amendments or args.retention
    )
    if args.retention or args.subwords:
        seeds = SUBWORD_SEEDS if args.subwords else RETENTION_SEEDS
        args.bindings = True
    elif args.amendments:
        seeds = AMENDMENT_SEEDS
        args.bindings = True
    elif args.grounding:
        seeds = GROUNDING_SEEDS[:1] if args.control else GROUNDING_SEEDS
        args.bindings = True
    elif args.relations:
        seeds = SCOPE_SEEDS if args.scope else RELATION_SEEDS
        args.bindings = True
    elif args.bindings:
        seeds = BINDING_SEEDS
    if args.train:
        train_design.require_worker(args.temporary)
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    supervision = [] if args.train and args.bindings else None
    spans = focus = None
    if args.train and (
        args.subwords
        or args.retention
        or ((args.grounding or args.amendments) and not args.control)
    ):
        from formacad.data import design_amendments, design_grounding

        size = design_amendments.TRAIN_SIZE if args.amendments else design_grounding.TRAIN_SIZE

        if args.retention and not args.control:
            focus = torch.full((size, 132), -100)
        spans = torch.full((size, len(design_text.ASSEMBLY_FIELDS), 2), -100)
    examples, requests, receipt = release(
        clauses=args.clauses,
        bindings=args.bindings,
        supervision=supervision,
        relations=args.relations,
        scope=args.scope,
        grounding=args.grounding,
        amendments=args.amendments,
        retention=args.retention,
        subwords=args.subwords,
        focus=focus,
        control=args.control,
        spans=spans,
    )
    print(
        {k: v for k, v in receipt.items() if k not in {"digest", "vocab", "inventory"}},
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
        if args.bindings:
            data += (torch.tensor(supervision, device="cuda"),)
        loss = binding_loss if args.bindings else inverse_loss
        if args.relations:
            data += (owner_labels(examples, requests, receipt["length"]).cuda(),)
            loss = relation_loss
        if spans is not None:
            data += (spans.cuda(),)
            loss = grounding_loss
        if focus is not None:
            data += (focus.cuda(),)
            loss = retention_loss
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
                extra_loss=loss,
                corrupt=lambda words: hide_words(words, eligible),
            )


if __name__ == "__main__":
    main()
