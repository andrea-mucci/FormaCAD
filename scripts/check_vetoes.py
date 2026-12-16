"""Replay the two shaft vetoes after calibration. Output aggregate JSON only.

Each arm sees the same three raw predictions. Individual reviews use the
benchmark's 0.95 threshold. Eligible reviews use zero before the locked vote.
Correct and wrong count returned drafts only. Withholding is the desired
outcome on every negative. Blocked counts compare to raw, added counts to
locked. Removing both checks still requires housing span, wall ownership,
quantity accounting (including explicit fit conversion), intent and valid CAD.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.inspect import design_consensus as consensus, design_scope
from formacad.models import design_text as text
from scripts import check_readability, design_benchmark, dialogue_benchmark as study


ARMS = {
    "locked": consensus.ShaftDiagnostic(),
    "no_insertion": consensus.ShaftDiagnostic(skip_insertion=True),
    "no_fit": consensus.ShaftDiagnostic(skip_fit=True),
    "neither": consensus.ShaftDiagnostic(skip_insertion=True, skip_fit=True),
}


def _decisions(query, raw, vocab, policy):
    """Run every downstream check, even for an originally vetoed proposal."""
    result = {"raw": dict(individual=raw, vote=[consensus.vote(raw, **policy)])}
    for arm, diagnostic in ARMS.items():
        individual = [design_scope.guard(query, p, vocab, diagnostic=diagnostic) for p in raw]
        eligible = [
            design_scope.guard(query, p, vocab, diagnostic=diagnostic, threshold=0) for p in raw
        ]
        result[arm] = dict(
            individual=individual, eligible=eligible, vote=[consensus.vote(eligible, **policy)]
        )
    if result["locked"]["vote"] != [design_scope.decide(query, raw, vocab, **policy)]:
        raise ValueError("diagnostic baseline changed the locked decision")
    return result


def _compare(saved, decisions, target, *, previous):
    for key, arm, level in (
        ("previous" if previous else "network", "raw", "individual"),
        ("previous_review" if previous else "review", "locked", "individual"),
        ("previous_consensus" if previous else "consensus", "locked", "vote"),
    ):
        if [design_benchmark.grade(p, target) for p in decisions[arm][level]] != saved[key]:
            raise ValueError(f"{key} diverged from primary shaft results")


def _count(group, query, target, decisions, vocab, complete=None):
    """A proposal can only be vetoed. A weaker arm cannot lose an accepted draft."""
    group["requests"] = group.get("requests", 0) + 1
    group["tokens"] = group.get("tokens", 0) + len(query.tokens)
    group["unknown"] = group.get("unknown", 0) + sum(t not in vocab for t in query.tokens)
    group["vocabulary"] = len(vocab)
    for arm, levels in decisions.items():
        totals = group.setdefault(arm, {})
        if arm != "raw":
            reasons = totals.setdefault("vetoes", {"correct": Counter(), "wrong": Counter()})
        for level, proposals in levels.items():
            counts = totals.setdefault(level, Counter())
            counts.update(
                attempts=len(proposals),
                correct=sum(p.program is not None and p.program == target for p in proposals),
                wrong=sum(p.program is not None and p.program != target for p in proposals),
                withheld=sum(p.program is None for p in proposals),
            )
            if target is not None and level == "individual":
                exact = [p.program == target for p in proposals]
                counts["with_correct_seed"] += any(exact)
                counts["unanimous_correct"] += all(exact)
            if complete is not None:
                # Count the pair once in its negative subgroup. The model
                # sees the two independent requests without the pairing.
                gold, positive = complete
                counts["paired_success"] += sum(
                    a.program == gold and b.program is None
                    for a, b in zip(positive[arm][level], proposals, strict=True)
                )
            if arm == "raw":
                continue
            source = decisions["raw"]["individual" if level == "eligible" else level]
            baseline = decisions["locked"][level]
            for raw, locked, current in zip(source, baseline, proposals, strict=True):
                if current.program is not None and current != raw:
                    raise ValueError("review introduced a draft")
                if locked.program is not None and current != locked:
                    raise ValueError("ablation lost a locked draft")
                if raw.program is None:
                    continue
                kind = "correct" if raw.program == target else "wrong"
                if current.program is None:
                    counts["blocked_" + kind] += 1
                    if level == "individual":
                        reasons[kind][current.reason] += 1
                elif locked.program is None:
                    counts["added_" + kind] += 1
            for kind in ("correct", "wrong"):
                counts.setdefault("blocked_" + kind, 0)
                counts.setdefault("added_" + kind, 0)


def measure(cases, queries, trios, vocab, policy, *, previous, metadata=None, evidence=None):
    """Keep the original negative labels on the earlier, exposed panel."""
    groups = defaultdict(dict)
    words = set(vocab)
    complete = None
    for i, (case, query, raw) in enumerate(zip(cases, queries, trios, strict=True)):
        if case.family != "shaft":
            continue
        decisions = _decisions(query, raw, words, policy)
        if evidence is not None:
            _compare(evidence[i], decisions, case.target, previous=previous)
        if case.target is not None:
            if i % 2 or complete is not None:
                raise ValueError("misaligned complete shaft")
            _count(groups["complete"], query, case.target, decisions, words)
            complete = (case.target, decisions)
        else:
            if not i % 2 or complete is None or cases[i - 1].family != "shaft":
                raise ValueError("unpaired shaft negative")
            label = metadata(i // 2)["negative"] if metadata else case.issue
            for group in ("negative", label):
                _count(groups[group], query, None, decisions, words, complete)
            complete = None
    if complete is not None or any(
        groups[k].get("requests") != 96 for k in ("complete", "negative")
    ):
        raise ValueError("expected 96 complete and 96 negative shafts")
    for group in groups.values():
        group["unknown_fraction"] = group["unknown"] / group["tokens"]
    return dict(groups)


@torch.inference_mode()
def _predict(networks, vocab, queries):
    result = []
    for start in range(0, len(queries), 48):
        batch = queries[start : start + 48]
        outputs = []
        for model in networks:
            check_readability.cool()
            outputs.append(text.predict(model, vocab, batch))
        result.extend(zip(*outputs, strict=True))
    return result


def run(previous, models, root=None):
    from formacad.eval import design_revisions

    cases = study.panel(amendments=True)
    old, new = study.GROUNDING_DEV, study.AMENDMENT_DEV
    if len(cases) != new + 384 or new - old != 384:
        raise ValueError("unexpected study boundaries")
    evidence = None
    if root is not None:
        if study.freeze(cases, models, previous, amendments=True) != study.read(
            root / "protocol.json"
        ):
            raise ValueError("primary experiment changed")
        if study.read(root / "review.json") != study.read(models / "review.json"):
            raise ValueError("expected the locked primary policy")
        evidence = study.read(root / "evidence.json")
        if len(evidence) != len(cases):
            raise ValueError("incomplete primary evidence")
    # Recreate the development batch overlapping the exposed panel. Gen-71
    # ran continuously. Gen-72 started a new batch at the fresh boundary.
    prefix = old % 48
    queries = study.queries(cases[old - prefix :], bindings=True)
    split = prefix + new - old
    result = {}
    for generation, folder in (("gen71", previous), ("gen72", models)):
        prior = generation == "gen71"
        networks, vocab, saved = consensus.load(folder, grounding=prior, amendments=not prior)
        policy = {k: saved[k] for k in ("votes", "threshold")}
        report = result[generation] = {"policy": policy}
        if prior:
            trios = _predict(networks, vocab, queries)
        else:
            trios = _predict(networks, vocab, queries[:split])
            trios.extend(_predict(networks, vocab, queries[split:]))
        for name, start, offset, metadata in (
            ("exposed", old, prefix, None),
            ("fresh", new, split, design_revisions.metadata),
        ):
            report[name] = measure(
                cases[start : start + 384],
                queries[offset : offset + 384],
                trios[offset : offset + 384],
                vocab,
                policy,
                previous=prior,
                metadata=metadata,
                evidence=None if evidence is None else evidence[start : start + 384],
            )
    return result


def word_check(
    cases, requests, records, vocab, policy, *, previous, retention=False, subwords=False
):
    """Post-study replay, admitting unknown words to the reviewer only.

    The encoder's vocabulary, original raw graphs, vote and every other
    guard stay fixed. Never expose a graph from the relaxed review.
    """
    from dataclasses import replace
    from formacad.inspect import design_measurements
    from formacad.eval import design_retention, design_revisions, design_subwords
    from scripts.check_dialogue import unpack

    reviewer = design_measurements if subwords or (retention and not previous) else design_scope
    panel = design_subwords if subwords else design_retention if retention else design_revisions

    words = set(vocab)
    raw, final = ("previous", "previous_consensus") if previous else ("network", "consensus")
    groups = defaultdict(Counter)
    for case, q, row in zip(cases, requests, records, strict=True):
        drafts = [unpack(r, case.target) for r in row[raw]]
        if len(drafts) != 3:
            raise ValueError("incomplete raw trio")
        if subwords or (retention and not previous):
            drafts = [
                replace(p, roles=tuple(roles))
                for p, roles in zip(
                    drafts,
                    row["previous_source_roles" if previous else "source_roles"],
                    strict=True,
                )
            ]
        base = reviewer.decide(q, drafts, words, **policy)
        if row[final] != [design_benchmark.grade(base, case.target)]:
            raise ValueError("unreproducible locked vote")
        alternative = reviewer.decide(q, drafts, words.union(q.tokens), **policy)
        if base.program is not None and alternative != base:
            raise ValueError("word diagnostic changed a locked draft")
        labels = ["complete"] if case.target else ["negative"]
        if case.family == "shaft":
            labels.append("shaft_" + labels[0])
        if case.split == "fresh":
            meta = panel.metadata(groups["fresh_all"]["requests"] // 2)
            labels.append(meta["kind" if case.target else "negative"])
        prefix = "fresh_" if case.split == "fresh" else "exposed_"
        # Counterfactuals never export a draft. Count even incorrect unanimity
        # and distinguish losses to thresholding from losses to review.
        stages = {"locked": base, "admitted": alternative}
        if retention or subwords:
            stages["unanimous"] = consensus.vote(drafts, votes=3, threshold=0)
            stages["confident"] = consensus.vote(drafts, **policy)
        for label in ["all", *labels]:
            c = groups[prefix + label]
            c.update(
                requests=1, tokens=len(q.tokens), unknown=sum(t not in words for t in q.tokens)
            )
            if (retention or subwords) and case.target:
                c["any_correct"] += int(any(p.program == case.target for p in drafts))
            for name, result in stages.items():
                c[name + "_correct"] += int(bool(result.program and result.program == case.target))
                c[name + "_wrong"] += int(bool(result.program and result.program != case.target))
    return dict(vocabulary=len(vocab), groups=dict(groups))


def vocabulary_replay(previous, models, root, *, retention=False, subwords=False):
    """Use only previously recorded proposals. No new fitting or inference."""
    options = dict(amendments=not (retention or subwords), retention=retention, subwords=subwords)
    cases = study.panel(**options)
    records = study.read(root / "evidence.json")
    if study.freeze(cases, models, previous, **options) != study.read(root / "protocol.json"):
        raise ValueError("primary experiment changed")
    if study.read(root / "review.json") != study.read(models / "review.json"):
        raise ValueError("expected the locked primary policy")
    queries = study.queries(cases, bindings=True)
    result = {}
    names = (
        ("gen73", "gen74") if subwords else ("gen72", "gen73") if retention else ("gen71", "gen72")
    )
    for generation, folder in zip(names, (previous, models), strict=True):
        prior = generation == names[0]
        _, vocab, saved = consensus.load(
            folder,
            grounding=generation == "gen71",
            amendments=generation == "gen72",
            retention=generation == "gen73",
            subwords=generation == "gen74",
        )
        policy = {k: saved[k] for k in ("votes", "threshold")}
        result[generation] = word_check(
            cases,
            queries,
            records,
            vocab,
            policy,
            previous=prior,
            retention=retention,
            subwords=subwords,
        )
    return result


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--root", type=Path, help="verify against the locked benchmark directory")
    parser.add_argument(
        "--vocabulary-only", action="store_true", help="post-study word veto replay"
    )
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-74 vote stages")
    version.add_argument(
        "--retention", action="store_true", help="Gen-73 vote stages with --vocabulary-only"
    )
    args = parser.parse_args()
    if (args.retention or args.subwords) and not args.vocabulary_only:
        parser.error("vote stages require --vocabulary-only")
    if args.vocabulary_only and args.root is None:
        parser.error("--vocabulary-only requires --root")
    result = (
        vocabulary_replay(
            args.previous, args.models, args.root, retention=args.retention, subwords=args.subwords
        )
        if args.vocabulary_only
        else run(args.previous, args.models, args.root)
    )
    print(json.dumps(result, allow_nan=False))
