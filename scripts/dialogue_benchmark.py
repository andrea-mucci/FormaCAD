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
BINDING_DEV = DEV + 384
BINDING_ARMS = (*ARMS, "previous_consensus")
RELATION_DEV = BINDING_DEV + 384
RELATION_ARMS = (*BINDING_ARMS, "directed", "converted", "no_owner", "no_issue")
SCOPE_DEV = RELATION_DEV + 384
GROUNDING_DEV = SCOPE_DEV + 384
AMENDMENT_DEV = GROUNDING_DEV + 384
RETENTION_DEV = AMENDMENT_DEV + 384
SUBWORD_DEV = RETENTION_DEV + 384
SCOPE_ARMS = (*RELATION_ARMS, "legacy_guard", "updated_guard")
read = private_io.read_unique
digest = train_design.digest


def _boundary(
    bindings,
    relations,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    if subwords:
        return SUBWORD_DEV
    if retention:
        return RETENTION_DEV
    if amendments:
        return AMENDMENT_DEV
    if grounding:
        return GROUNDING_DEV
    if scope:
        return SCOPE_DEV
    return RELATION_DEV if relations else BINDING_DEV if bindings else DEV


def _seeds(
    bindings,
    relations,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    if subwords:
        return consensus.SUBWORD_SEEDS
    if retention:
        return consensus.RETENTION_SEEDS
    if amendments:
        return consensus.AMENDMENT_SEEDS
    if grounding:
        return consensus.GROUNDING_SEEDS
    if scope:
        return consensus.SCOPE_SEEDS
    return (
        consensus.RELATION_SEEDS
        if relations
        else consensus.BINDING_SEEDS
        if bindings
        else consensus.SEEDS
    )


def _prior_seeds(
    bindings,
    relations,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    if subwords:
        return consensus.RETENTION_SEEDS
    if retention:
        return consensus.AMENDMENT_SEEDS
    if amendments:
        return consensus.GROUNDING_SEEDS
    if grounding:
        return consensus.SCOPE_SEEDS
    if scope:
        return consensus.RELATION_SEEDS
    return (
        consensus.BINDING_SEEDS
        if relations
        else consensus.SEEDS
        if bindings
        else train_assemblies.SEEDS
    )


def panel(
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    if bindings or relations or scope or grounding or amendments or retention or subwords:
        if subwords:
            from formacad.eval import design_subwords as challenge

            previous_label, previous = "retention", panel(retention=True)
        elif retention:
            from formacad.eval import design_retention as challenge

            previous_label, previous = "revisions", panel(amendments=True)
        elif amendments:
            from formacad.eval import design_revisions as challenge

            previous_label, previous = "attribution", panel(grounding=True)
        elif grounding:
            from formacad.eval import design_attribution as challenge

            previous_label, previous = "references", panel(scope=True)
        elif scope:
            from formacad.eval import design_references as challenge

            previous_label, previous = "pairs", panel(relations=True)
        elif relations:
            from formacad.eval import design_pairs as challenge

            previous_label, previous = "components", panel(bindings=True)
        else:
            from formacad.eval import design_components as challenge

            previous_label, previous = "dialogue", panel()

        exposed = [
            assembly.Case(
                previous_label if c.split == "fresh" else c.split,
                c.family,
                c.issue,
                c.text,
                c.target,
            )
            for c in previous
        ]
        rows = challenge.records()
        for i, row in enumerate(rows):
            if row["pair"] != i // 2 or (row["target"] is None) != bool(i % 2):
                raise ValueError("unmatched challenge")
        fresh = [
            assembly.Case("fresh", r["family"], r["issue"], r["text"], r["target"]) for r in rows
        ]
        if grounding or amendments or retention or subwords:
            if amendments or retention or subwords:
                _check_revisions(fresh, challenge)
            else:
                _check_matched_numbers(fresh)
            known = {assembly._identifier(c.target) for c in exposed if c.target}
            new = {assembly._identifier(c.target) for c in fresh if c.target}
            if len(new) != 192 or not known.isdisjoint(new):
                raise ValueError("repeated challenge target")
        return exposed + fresh
    return list(assembly.panel()) + [
        assembly.Case("fresh", c.family, c.group, c.text, c.target) for c in design_dialogue.cases()
    ]


def _check_matched_numbers(fresh):
    """For Gen-71 the complete and ambiguous versions must share all numbers."""
    from collections import Counter

    negatives = Counter()
    for yes, no in zip(fresh[::2], fresh[1::2], strict=True):
        original, changed = queries([yes, no], bindings=True)
        if (
            yes.issue != "complete"
            or yes.family != no.family
            or original.numbers != changed.numbers
        ):
            raise ValueError("unmatched quantities")
        negatives[no.issue] += 1
    if negatives != dict(omission=64, unsupported=64, conflict=64):
        raise ValueError("unexpected challenge mix")


def _check_revisions(fresh, challenge):
    """Lock the paired design and the number streams before evaluating models."""
    from collections import Counter

    cells = Counter()
    for i, (yes, no) in enumerate(zip(fresh[::2], fresh[1::2], strict=True)):
        info = challenge.metadata(i)
        kind, defect = info["kind"], info["negative"]
        cells[kind, defect] += 1
        original, changed = queries([yes, no], bindings=True)
        issue = "omission" if defect in {"withdrawn", "ambiguous"} else defect
        if yes.issue != "complete" or no.issue != issue or yes.family != no.family:
            raise ValueError("unmatched change")
        if (defect != "conflict" or kind == "corrected") and original.numbers != changed.numbers:
            raise ValueError("unmatched numbers in amendment")
    if cells != {
        (a, b): 16
        for a in ("ordinary", "retained", "corrected")
        for b in ("withdrawn", "ambiguous", "conflict", "unsupported")
    }:
        raise ValueError("unexpected revision balance")


def snapshot(
    models,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    seeds = _seeds(bindings, relations, scope, grounding, amendments, retention, subwords)
    return {str(s): digest(models / f"{s}.pt") for s in seeds}


def freeze(
    cases,
    models,
    previous,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    boundary = _boundary(bindings, relations, scope, grounding, amendments, retention, subwords)
    if (
        len(cases) != boundary + 384
        or len(set(c.text for c in cases)) != len(cases)
        or any((c.split == "fresh") != (i >= boundary) for i, c in enumerate(cases))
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
    extra = {}
    if bindings:
        from formacad.data import design_bindings
        from formacad.eval import design_components
        from formacad.inspect import design_binding_review

        modules += (design_bindings, design_components, design_binding_review)
        extra = dict(
            prior_policy=digest(previous / "review.json"),
            votes=[3],
            primary="consensus-previous_consensus",
            promotion=dict(minimum_per_seed_family=0.90, max_wrong=0, lower_change_above=0),
        )
    if relations:
        from formacad.data import design_relations as training
        from formacad.eval import design_pairs
        from formacad.inspect import design_relations as review

        modules += (training, design_pairs, review)
        extra["promotion"].update(
            require_shaft_vote_gain=["dialogue", "components", "fresh"],
            max_additional_raw_negative_errors=0,
        )
        extra["resampling"] = "stratified-by-family-within-swap-clusters"
    if scope or grounding or amendments or retention or subwords:
        from formacad.data import design_scope as release
        from formacad.eval import design_references
        from formacad.inspect import design_scope as reviewer

        modules += (release, design_references, reviewer)
        extra["promotion"]["require_shaft_vote_gain"].insert(2, "pairs")
    if grounding or amendments or retention or subwords:
        from formacad.data import design_grounding
        from formacad.eval import design_attribution

        modules += (design_grounding, design_attribution)
        extra["promotion"]["require_shaft_vote_gain"].insert(3, "references")
        extra["reviewer"] = "design_scope for both generations"
        extra["matched_numbers"] = True
    elif scope:
        extra["diagnostics"] = {
            "legacy_guard": "current weights and threshold, previous reviewer",
            "updated_guard": "previous weights and threshold, current reviewer",
        }
    if amendments or retention or subwords:
        from formacad.data import design_amendments
        from formacad.eval import design_revisions

        modules += (design_amendments, design_revisions)
        extra["promotion"]["require_shaft_vote_gain"].insert(4, "attribution")
        extra["matched_numbers"] = "except ordinary and retained conflicts"
        extra["resampling"] = "paired drawings stratified by family"
        extra["corrections"] = dict(
            arms=["previous", "network", "previous_consensus", "consensus"],
            kinds=["ordinary", "corrected", "retained"],
            defects=["withdrawn", "ambiguous", "conflict", "unsupported"],
            paired_loss_seeds=list(consensus.AMENDMENT_SEEDS),
            evidence="strict endpoints and equivalent punctuation or optional leading article",
            obsolete="literal at source position, role and final field scored separately",
        )
    if retention or subwords:
        from formacad.data import design_retention as release
        from formacad.eval import design_retention as panel_source
        from formacad.inspect import design_measurements

        modules += (release, panel_source, design_measurements)
        extra["promotion"]["require_shaft_vote_gain"].insert(5, "revisions")
        extra["reviewer"] = "design_scope prior, design_measurements current"
        extra["corrections"].update(
            paired_loss_seeds=list(consensus.RETENTION_SEEDS),
            focus_weights=[0.15, 0.0],
            reference="Gen-71 fixed size, seeds, vocabulary, optimizer and batch shapes",
        )
    if subwords:
        from formacad.eval import design_subwords
        from formacad.models import subwords as encoder

        modules += (design_subwords, encoder)
        extra["promotion"]["require_shaft_vote_gain"].insert(6, "retention")
        extra["reviewer"] = "design_measurements for both generations"
        extra["corrections"].update(
            paired_loss_seeds=list(consensus.SUBWORD_SEEDS),
            focus_weights=[0.0, 0.0],
            reference="Matched whole-word encoder, identical data and optimizer",
            tokenizers=["pieces", "words"],
        )
    inputs = [
        [c.split, c.family, c.issue, c.text, c.target.to_dict() if c.target else None]
        for c in cases
    ]
    return dict(
        panel=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        source={m.__name__: digest(Path(m.__file__)) for m in modules},
        study=digest(Path(__file__)),
        development=boundary,
        **extra,
        prior=[
            digest(previous / f"{s}.pt")
            for s in _prior_seeds(
                bindings, relations, scope, grounding, amendments, retention, subwords
            )
        ],
        releases=[digest(p / "release.json") for p in (previous, models)],
        draws=bench.DRAWS,
        seeds=list(_seeds(bindings, relations, scope, grounding, amendments, retention, subwords)),
        levels=list(consensus.LEVELS),
    )


def queries(cases, clauses=True, *, bindings=False):
    return [
        text.parse(c.text, clauses=clauses, bindings=bindings, limit=text.INFERENCE_LIMIT)
        for c in cases
    ]


def controls(
    cases,
    prior,
    receipt,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    items, encoded, regenerated = train_assemblies.release(
        clauses=not bindings,
        bindings=bindings,
        relations=relations,
        scope=scope,
        grounding=grounding,
        amendments=amendments,
        retention=retention,
        subwords=subwords,
    )
    if regenerated != receipt:
        raise ValueError("changed synthetic release")
    texts = {c.text for c in cases}
    targets = {assembly._identifier(c.target) for c in cases if c.target}
    for item in items:
        if item.text in texts or assembly._identifier(item.target) in targets:
            raise ValueError("training overlap")
        if item.target:
            design.validate(item.target)
    current = queries(cases, bindings=bindings)
    earlier = current if relations else queries(cases, bindings)
    fixed = text.Proposal(next(item.target for item in items if item.target), "draft")
    matches = design_controls.retrieve(items, encoded, current, conventions=relations)
    result = []
    for c, q, old, (near, aligned, *extra) in zip(cases, current, earlier, matches, strict=True):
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
        names = (*bench.CONTROLS, "directed", "converted") if relations else bench.CONTROLS
        for name, proposal in zip(names, (*methods, *extra), strict=True):
            row[name] = [bench.grade(proposal, c.target)]
        result.append(row)
    return result


@torch.inference_mode()
def infer(
    cases,
    records,
    models,
    vocabulary,
    *,
    clauses,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
    prior_policy=None,
):
    reviewer = consensus
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    if subwords or (retention and clauses):
        from formacad.inspect import design_measurements as reviewer
    elif retention or amendments or grounding or (scope and clauses):
        from formacad.inspect import design_scope as reviewer
    elif scope or (relations and clauses):
        from formacad.inspect import design_relations as reviewer
    elif relations or (bindings and clauses):
        from formacad.inspect import design_binding_review as reviewer
    key, checked = ("network", "review") if clauses else ("previous", "previous_review")
    parsed = queries(cases, clauses or bindings, bindings=relations or (bindings and clauses))
    proposed = [[] for _ in cases]
    for model in models:
        for i in range(0, len(parsed), 48):
            check_readability.cool()
            batch = parsed[i : i + 48]
            if relations and clauses:
                output = text.forward_batch(
                    model, batch, vocabulary, max(len(r.tokens) for r in batch)
                )
                for arm, kwargs in (
                    ("no_owner", {"owners": False}),
                    ("no_issue", {"issues": False}),
                ):
                    for j, p in enumerate(text.predictions(model, batch, output, **kwargs), i):
                        records[j].setdefault(arm, []).append(bench.grade(p, cases[j].target))
                proposals = text.predictions(model, batch, output)
            else:
                proposals = text.predict(model, vocabulary, batch)
            for batch_index, p in enumerate(proposals, i):
                proposed[batch_index].append(p)
        print(key, len(parsed), "attempted", flush=True)
    eligible = []
    for c, row, q, trio in zip(cases, records, parsed, proposed, strict=True):
        row[key] = [bench.grade(p, c.target) for p in trio]
        if subwords or (retention and clauses):
            field = "source_roles" if clauses else "previous_source_roles"
            row[field] = [list(p.roles) for p in trio]
        if clauses or bindings:
            selected = [reviewer.guard(q, p, vocabulary) for p in trio]
            eligible.append([reviewer.guard(q, p, vocabulary, threshold=0) for p in trio])
            if not clauses:
                voted = consensus.vote(eligible[-1], **prior_policy)
                row["previous_consensus"] = [bench.grade(voted, c.target)]
                if scope:
                    from formacad.inspect import design_scope

                    updated = design_scope.decide(q, trio, vocabulary, **prior_policy)
                    row["updated_guard"] = [bench.grade(updated, c.target)]
        else:
            selected = [
                cli.confirm_intent(q, design_review.guard(q, p, vocabulary, extended=True))
                for p in trio
            ]
        row[checked] = [bench.grade(p, c.target) for p in selected]
    return eligible


def calibrate(
    cases,
    eligible,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    if len(cases) != _boundary(
        bindings, relations, scope, grounding, amendments, retention, subwords
    ) or any(c.split == "fresh" for c in cases):
        raise ValueError("calibration is restricted to the complete development panel")
    options = []
    for votes in (3,) if bindings else (2, 3):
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


def clustered_interval(
    values,
    cases,
    rng,
    *,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    """Keep both swap twins together and keep the family mix fixed."""
    if subwords:
        from formacad.eval import design_subwords as challenge
    elif retention:
        from formacad.eval import design_retention as challenge
    elif amendments:
        from formacad.eval import design_revisions as challenge
    elif grounding:
        from formacad.eval import design_attribution as challenge
    elif scope:
        from formacad.eval import design_references as challenge
    else:
        from formacad.eval import design_pairs as challenge

    twin = {} if subwords or retention or amendments else {b: a for a, b in challenge.swaps()}
    pairs = {r["text"]: r["pair"] for r in challenge.records()}
    groups = defaultdict(lambda: defaultdict(list))
    for value, (case, _) in zip(values, cases, strict=True):
        pair = pairs[case.text]
        groups[case.family][twin.get(pair, pair)].append(value)
    samples = np.zeros(bench.DRAWS)
    for clusters in groups.values():
        sizes = defaultdict(list)
        for cluster in clusters.values():
            sizes[len(cluster)].append(sum(cluster))
        for totals in sizes.values():
            indices = rng.integers(len(totals), size=(bench.DRAWS, len(totals)))
            samples += np.asarray(totals)[indices].sum(axis=1)
    return np.quantile(samples / len(values), [0.025, 0.975]).tolist()


def summarize(
    cases,
    records,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    arms = (
        SCOPE_ARMS if scope else RELATION_ARMS if relations else BINDING_ARMS if bindings else ARMS
    )
    groups = defaultdict(list)
    if grounding or amendments or retention or subwords:
        # Pair each negative category with its own complete controls. No
        # omission here is detectable by simply counting measurements.
        fresh = [(c, r) for c, r in zip(cases, records, strict=True) if c.split == "fresh"]
        for yes, (no, _) in zip(fresh[::2], fresh[1::2], strict=True):
            groups["before_" + no.issue].append(yes)
    elif scope:
        # A bushing length without its datum keeps the same numbers. Score it
        # separately from deletions, which can be detected just by counting.
        fresh = [(c, r) for c, r in zip(cases, records, strict=True) if c.split == "fresh"]
        for (yes, good), (no, bad) in zip(fresh[::2], fresh[1::2], strict=True):
            if no.issue == "omission":
                original, changed = queries([yes, no], bindings=True)
                if original.numbers == changed.numbers:
                    groups["ambiguous_length"].append((no, bad))
                    groups["explicit_length"].append((yes, good))
                else:
                    groups["omitted_quantity"].append((no, bad))
        if len(groups["ambiguous_length"]) != 12 or len(groups["omitted_quantity"]) != 52:
            raise ValueError("unexpected omission types")
    for c, r in zip(cases, records, strict=True):
        if c.split == "fresh":
            groups["complete" if c.target else "negative"].append((c, r))
            groups[c.family if c.target else "ask_" + c.issue].append((c, r))
        else:
            groups["dev_" + c.split].append((c, r))
            if relations and c.family == "shaft" and c.target:
                groups["shaft_" + c.split].append((c, r))
            groups["dev_complete" if c.target else "dev_negative"].append((c, r))
    rng = np.random.default_rng(
        _seeds(bindings, relations, scope, grounding, amendments, retention, subwords)[0]
    )
    result = {}
    for label, group in groups.items():
        stats = {arm: assembly.metrics(group, arm) for arm in arms}
        comparisons = {}
        if label in {"complete", "negative", "plate", "ring", "planter", "shaft"}:
            comparisons_to_run = (
                ("network", "previous"),
                ("review", "previous_review"),
                ("consensus", "previous_consensus" if bindings else "previous_review"),
                ("consensus", "transfer"),
            )
            if relations:
                comparisons_to_run += (
                    ("consensus", "converted"),
                    ("network", "no_owner"),
                    ("network", "no_issue"),
                )
            if scope:
                comparisons_to_run += (
                    ("consensus", "legacy_guard"),
                    ("updated_guard", "previous_consensus"),
                )
            for new, old in comparisons_to_run:
                diffs = [
                    sum(d["exact"] for d in r[new]) / len(r[new])
                    - sum(d["exact"] for d in r[old]) / len(r[old])
                    for _, r in group
                ]
                comparisons[new + "-" + old] = dict(
                    delta=float(np.mean(diffs)),
                    ci=clustered_interval(
                        diffs,
                        group,
                        rng,
                        scope=scope,
                        grounding=grounding,
                        amendments=amendments,
                        retention=retention,
                        subwords=subwords,
                    )
                    if relations
                    else bench.interval(diffs, rng),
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
    for arm in arms:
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


def check_subword_pair(prior, receipt):
    """The matched word control cannot vote or enter calibration."""
    if (
        prior.get("retention") is not True
        or prior.get("focus_weight") != train_assemblies.FOCUS_WEIGHT
        or receipt.get("subwords") is not True
        or receipt.get("tokenizer") != "pieces"
        or receipt.get("span_weight") != train_assemblies.SPAN_WEIGHT
    ):
        raise ValueError("expected Gen-73 main and Gen-74 subword checkpoints")
    # Both arms have identical drawing and training metadata except for the
    # loss switch and representation. Validate all shared fields, including
    # the digest over ordered prompts, labels and span offsets.
    expected = {k: v for k, v in prior.items() if k not in {"retention", "focus_weight"}}
    pieces = text.Pieces(expected["vocab"], text.LENGTH_UNITS | text.ANGLE)
    expected.update(subwords=True, tokenizer="pieces", inventory=pieces.fingerprint)
    if receipt != expected:
        raise ValueError("unmatched subword release or inventory")


def run(
    previous,
    models,
    root,
    *,
    prepare=False,
    verify=False,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    boundary = _boundary(bindings, relations, scope, grounding, amendments, retention, subwords)
    if sum((scope, grounding, amendments, retention, subwords)) > 1:
        raise ValueError("select only one study")
    options = dict(
        bindings=bindings,
        relations=relations,
        scope=scope,
        grounding=grounding,
        amendments=amendments,
        retention=retention,
        subwords=subwords,
    )
    cases = panel(**options)
    plan = freeze(cases, models, previous, **options)
    if prepare:
        private_io.private_output(root)
    write_once(root / "protocol.json", plan, not prepare)
    prior, receipt = (read(p / "release.json") for p in (previous, models))
    if subwords:
        check_subword_pair(prior, receipt)
    if retention and (
        not receipt.get("retention") or receipt.get("focus_weight") != train_assemblies.FOCUS_WEIGHT
    ):
        raise ValueError("main retention checkpoints required")
    baseline = root / "controls.json"
    if prepare or verify:
        rows = controls(cases, prior, receipt, **options)
        print("Controls and training split checked", flush=True)
        policy = None
        if bindings:
            _, old_vocab, saved = (
                consensus.load(previous, retention=True)
                if subwords
                else consensus.load(previous, amendments=True)
                if retention
                else consensus.load(previous, grounding=True)
                if amendments
                else consensus.load(previous, scope=True)
                if grounding
                else consensus.load(previous, bindings=not scope, relations=scope)
                if relations
                else consensus.load(previous)
            )
            if old_vocab != prior["vocab"]:
                raise ValueError("changed prior vocabulary")
            policy = {k: saved[k] for k in ("votes", "threshold")}
        previous_models = train_design.verify(
            previous,
            prior,
            seeds=_prior_seeds(
                bindings, relations, scope, grounding, amendments, retention, subwords
            ),
            extended=True,
        )
        infer(
            cases,
            rows,
            previous_models,
            prior["vocab"],
            clauses=False,
            **options,
            prior_policy=policy,
        )
        # Reuse the same native checker on supplied drawings including model misses.
        drawings = assembly.drawings(
            [
                assembly.Case(c.family, c.family, c.issue, c.text, c.target)
                for c in cases[boundary:]
            ],
            root,
        )
        for i, outcome in drawings.items():
            rows[boundary + int(i)]["drawing"] = outcome
        write_once(baseline, rows, verify)
        write_once(root / "controls.sha256", digest(baseline), verify)
        if prepare:
            return
    else:
        rows = read(baseline)
    if read(root / "controls.sha256") != digest(baseline) or len(rows) != len(cases):
        raise ValueError("control record changed")
    hashes = snapshot(models, **options)
    write_once(root / "snapshot.json", hashes, verify)
    loaded = train_design.verify(models, receipt, seeds=plan["seeds"], extended=True)
    good = infer(
        cases[:boundary],
        rows[:boundary],
        loaded,
        receipt["vocab"],
        clauses=True,
        **options,
    )
    policy = calibrate(cases[:boundary], good, **options)
    write_once(root / "review.json", dict(**policy, checkpoints=hashes), verify)
    print("Development decision locked", policy, flush=True)
    good.extend(
        infer(
            cases[boundary:],
            rows[boundary:],
            loaded,
            receipt["vocab"],
            clauses=True,
            **options,
        )
    )
    for c, row, trio in zip(cases, rows, good, strict=True):
        row["consensus"] = [bench.grade(consensus.vote(trio, **policy), c.target)]
    if scope:
        # Keep the new threshold and predictions fixed, changing only the guard.
        from formacad.inspect import design_relations

        for c, row, q in zip(cases, rows, queries(cases, bindings=True), strict=True):
            raw = [
                text.Proposal(
                    assembly.design_schema.Program.from_dict(p["draft"]) if p["draft"] else None,
                    p["reason"],
                    p["confidence"],
                )
                for p in row["network"]
            ]
            legacy = design_relations.decide(q, raw, receipt["vocab"], **policy)
            row["legacy_guard"] = [bench.grade(legacy, c.target)]
    if snapshot(models, **options) != hashes or freeze(cases, models, previous, **options) != plan:
        raise ValueError("study changed")
    summary = summarize(cases, rows, **options)
    private_io.study_results(root, rows, summary, verify=verify)
    print("Scored", len(rows), "requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "output"):
        parser.add_argument(key, type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-74 subword study")
    version.add_argument("--retention", action="store_true", help="Gen-73 balanced revisions")
    version.add_argument("--amendments", action="store_true", help="Gen-72 revised measurements")
    version.add_argument("--grounding", action="store_true", help="Gen-71 matched quantities")
    version.add_argument("--scope", action="store_true", help="Gen-70 reference challenge")
    version.add_argument("--relations", action="store_true", help="Gen-69 component swaps")
    version.add_argument("--bindings", action="store_true", help="Gen-68 matched panel")
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "score", "verify"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(
        args.previous,
        args.models,
        args.output,
        prepare=args.prepare,
        verify=args.verify,
        bindings=args.bindings,
        relations=args.relations,
        scope=args.scope,
        grounding=args.grounding,
        amendments=args.amendments,
        retention=args.retention,
        subwords=args.subwords,
    )


if __name__ == "__main__":
    main()
