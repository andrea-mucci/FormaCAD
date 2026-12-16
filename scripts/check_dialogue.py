"""Recount Gen-67 through Gen-74 evidence and review decisions without inference or CAD."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from formacad.cli import design as cli
from formacad.data import private_io
from formacad.data.design_schema import Program
from formacad.inspect import design_review
from formacad.models import design_text
from scripts import design_benchmark

_THRESHOLDS = (0.80, 0.90, 0.95, 0.99, 0.999)
_REPLICATED = {"previous", "previous_review", "network", "review"}
_METHODS = {
    "constant": "Fixed graph",
    "nearest": "Nearest graph",
    "transfer": "Aligned retrieval",
    "parser": "Rule parser",
    "previous": "Gen-66",
    "network": "Gen-67",
}


def _check(actual, expected, message):
    # JSON equality keeps Boolean flags distinct from 0/1 and rejects nonfinite scores.
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    if canonical(actual) != canonical(expected):
        raise ValueError(message)


def unpack(row, target):
    draft = Program.from_dict(row["draft"]) if row["draft"] is not None else None
    score = row["confidence"]
    if type(score) not in (float, int) or not 0 <= score <= 1 or not isinstance(row["reason"], str):
        raise ValueError("invalid proposal")
    proposal = design_text.Proposal(draft, row["reason"], score)
    _check(row, design_benchmark.grade(proposal, target), "inconsistent grade")
    return proposal


def winner(eligible, votes, threshold):
    """Three reviewers, strict majority of identical eligible source programs."""
    accepted = [p.program for p in eligible if p.program is not None and p.confidence >= threshold]
    return next((p for p in accepted if accepted.count(p) >= votes), None)


def select_policy(development, *, bindings=False):
    """Optimize exact returns under zero erroneous returns, with deterministic tie breaks."""
    options = []
    for votes in (3,) if bindings else (2, 3):
        for threshold in _THRESHOLDS:
            correct = 0
            for target, eligible in development:
                decision = winner(eligible, votes, threshold)
                if decision is not None:
                    if decision != target:
                        break
                    correct += 1
            else:
                options.append((correct, votes, threshold))
    _, votes, threshold = max(options, default=(0, 3, 1.01))
    return dict(votes=votes, threshold=threshold)


def _requests(case, row, prior, vocab, *, bindings=False, relations=False):
    if (case.split, case.family, case.issue) != (row["split"], row["family"], row["issue"]):
        raise ValueError("misaligned case")
    old = design_text.parse(case.text, limit=192, clauses=bindings, bindings=relations)
    new = design_text.parse(case.text, limit=192, clauses=not bindings, bindings=bindings)
    for prefix, request, words in (("prior_", old, prior), ("", new, vocab)):
        _check(row[prefix + "tokens"], len(request.tokens), "incorrect token count")
        _check(
            row[prefix + "unknown"],
            sum(t not in words for t in request.tokens),
            "incorrect unknown count",
        )
    if ("drawing" in row) != (case.split == "fresh" and case.target is not None):
        raise ValueError("incorrect drawing selection")
    if "drawing" in row:
        drawing = row["drawing"]
        if (
            type(drawing["direct"]) is not bool
            or type(drawing["edited"]) is not bool
            or (drawing["edited"] and not drawing["direct"])
        ):
            raise ValueError("impossible drawing outcome")
    return old, new


def _check_vote(reviewer, request, vocab, raw, individual, consensus, policy):
    eligible = []
    for proposal, final in zip(raw, individual, strict=True):
        if reviewer.guard(request, proposal, vocab, threshold=0.95) != final:
            raise ValueError("individual review disagreement")
        eligible.append(reviewer.guard(request, proposal, vocab, threshold=0))
    decision = reviewer.decide(request, raw, vocab, **policy)
    if decision != consensus or decision.program != winner(eligible, **policy):
        raise ValueError("consensus disagreement")
    return eligible


def _restore_roles(raw, sources, request):
    """Retain the actual occurrence decisions for every measurement reviewer."""
    from formacad.models.design_text import ASSEMBLY_ROLES

    restored = []
    for proposal, roles in zip(raw, sources, strict=True):
        if not isinstance(roles, list) or len(roles) != (
            len(request.positions) if proposal.program else 0
        ):
            raise ValueError("unmatched source occurrences")
        if proposal.program and (
            any(role not in ASSEMBLY_ROLES for role in roles)
            or sorted(k for k in roles if k != "ignore") != sorted(proposal.program.values)
        ):
            raise ValueError("unexpected source roles")
        restored.append(replace(proposal, roles=tuple(roles)))
    return restored


def _review(
    case,
    row,
    arms,
    prior,
    vocab,
    policy,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
    prior_policy=None,
):
    from formacad.inspect import design_consensus

    old, new = _requests(case, row, prior, vocab, bindings=bindings, relations=relations)
    decoded = {}
    for arm in arms:
        if len(row[arm]) != (
            3 if arm in _REPLICATED or (relations and arm in {"no_owner", "no_issue"}) else 1
        ):
            raise ValueError("incomplete decisions")
        decoded[arm] = [unpack(g, case.target) for g in row[arm]]
    if bindings:
        from formacad.inspect import design_binding_review

        from formacad.inspect import design_relations

        if retention or subwords:
            from formacad.inspect import design_measurements, design_scope

            reviewer = design_measurements
            prior_reviewer = design_measurements if subwords else design_scope
            decoded["network"] = _restore_roles(decoded["network"], row["source_roles"], new)
            if subwords:
                decoded["previous"] = _restore_roles(
                    decoded["previous"], row["previous_source_roles"], old
                )
        elif grounding or amendments:
            from formacad.inspect import design_scope as reviewer

            prior_reviewer = reviewer
        elif scope:
            from formacad.inspect import design_scope as reviewer

            prior_reviewer = design_relations
            # Reproduce both fixed-threshold reviewer substitutions.
            for guard, request, predictions, vocabulary, params, arm in (
                (reviewer, old, "previous", prior, prior_policy, "updated_guard"),
                (prior_reviewer, new, "network", vocab, policy, "legacy_guard"),
            ):
                decision = guard.decide(request, decoded[predictions], vocabulary, **params)
                if decoded[arm] != [decision]:
                    raise ValueError("review substitution disagreement")
        elif relations:
            prior_reviewer, reviewer = design_binding_review, design_relations
        else:
            prior_reviewer, reviewer = design_consensus, design_binding_review

        _check_vote(
            prior_reviewer,
            old,
            prior,
            decoded["previous"],
            decoded["previous_review"],
            decoded["previous_consensus"][0],
            prior_policy,
        )
    else:
        reviewer = design_consensus
        for raw, final in zip(decoded["previous"], decoded["previous_review"], strict=True):
            checked = design_review.guard(old, raw, prior, extended=True)
            if cli.confirm_intent(old, checked) != final:
                raise ValueError("prior CLI disagreement")
    eligible = _check_vote(
        reviewer,
        new,
        vocab,
        decoded["network"],
        decoded["review"],
        decoded["consensus"][0],
        policy,
    )
    return decoded, eligible


def _counts(group, arm):
    """Reconstruct counts from program equality, independently of the stored grades."""
    replicas = len(group[0][2][arm])
    by_seed = [0] * replicas
    returned = wrong = structure = edited = native = swaps = 0
    fields = {}
    for case, row, decisions in group:
        target = case.target
        for i, proposal in enumerate(decisions[arm]):
            graph = proposal.program
            exact = graph == target
            by_seed[i] += exact
            if graph is not None:
                returned += 1
                wrong += not exact
            if target is None:
                continue
            if "drawing" in row:
                native += 1
                edited += exact and row["drawing"]["edited"]
            match = graph is not None and graph.ops == target.ops
            structure += match
            if match and case.family == "plate":
                x, y = target.values["length"], target.values["width"]
                swaps += x != y and (graph.values["width"], graph.values["length"]) == (x, y)
            for name, value in target.values.items():
                field = fields.setdefault(name, dict(n=0, bound=0, exact=0, absolute=0.0))
                field["n"] += 1
                if match:
                    error = abs(graph.values[name] - value)
                    field["bound"] += 1
                    field["absolute"] += error
                    field["exact"] += error == 0
    return dict(
        n=len(group) * replicas,
        exact=sum(by_seed),
        by_seed=by_seed,
        returned=returned,
        wrong=wrong,
        structure=structure,
        swaps=swaps,
        native=native,
        edited=edited,
        fields=fields,
    )


def _fresh(
    rows, arms, summary, *, grounding=False, amendments=False, retention=False, subwords=False
):
    complete, negative = rows[::2], rows[1::2]
    for (yes, _, _), (no, _, _) in zip(complete, negative, strict=True):
        if yes.target is None or no.target is not None or yes.family != no.family:
            raise ValueError("invalid pair")
    result = {}
    groups = {"complete": complete, "negative": negative}
    for family in dict.fromkeys(case.family for case, _, _ in complete):
        groups[family] = [r for r in complete if r[0].family == family]
    if grounding or amendments or retention or subwords:
        for issue in ("omission", "unsupported", "conflict"):
            indices = [i for i, (case, _, _) in enumerate(negative) if case.issue == issue]
            expected = (
                (96 if issue == "omission" else 48) if amendments or retention or subwords else 64
            )
            if len(indices) != expected:
                raise ValueError("unexpected challenge mix")
            groups["before_" + issue] = [complete[i] for i in indices]
            groups["ask_" + issue] = [negative[i] for i in indices]
    for label, group in groups.items():
        stored = summary[label]
        totals = {
            k: sum(row[k] for _, row, _ in group)
            for k in ("tokens", "unknown", "prior_tokens", "prior_unknown")
        }
        totals["attempts"] = len(group)
        _check({k: stored[k] for k in totals}, totals, "incorrect request totals")
        totals["arms"] = {}
        for arm in arms:
            counts = _counts(group, arm)
            if label == "complete":
                counts["pairs"] = sum(
                    proposal.program == case.target and refusal.program is None
                    for (case, _, yes), (_, _, no) in zip(complete, negative, strict=True)
                    for proposal, refusal in zip(yes[arm], no[arm], strict=True)
                )
            saved = stored["arms"][arm]
            _check({k: saved[k] for k in counts}, counts, f"incorrect totals for {label}/{arm}")
            fields = counts.pop("fields")
            if label == "complete":
                for field in fields.values():
                    field["mae"] = field["absolute"] / field["bound"] if field["bound"] else None
                counts["fields"] = fields
            totals["arms"][arm] = counts
        result[label] = totals
    return result


def policy_curve(pairs):
    """Report whole-program risk and coverage at every development operating point."""
    curve = []
    for votes in (2, 3):
        for threshold in _THRESHOLDS:
            correct = positive_errors = negative_errors = 0
            for target, eligible in pairs:
                graph = winner(eligible, votes, threshold)
                if graph is None:
                    continue
                if target is None:
                    negative_errors += 1
                elif target == graph:
                    correct += 1
                else:
                    positive_errors += 1
            wrong = positive_errors + negative_errors
            returned = correct + wrong
            curve.append(
                dict(
                    votes=votes,
                    threshold=threshold,
                    n=len(pairs),
                    correct=correct,
                    positive_errors=positive_errors,
                    negative_errors=negative_errors,
                    returned=returned,
                    coverage=returned / len(pairs),
                    risk=wrong / returned if returned else None,
                )
            )
    return curve


def _omissions(
    fresh,
    arms,
    *,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    """A refusal earns targeted credit only for the precise missing field."""
    if subwords:
        from formacad.eval import design_subwords as design_components

        relations = True
    elif retention:
        from formacad.eval import design_retention as design_components

        relations = True
    elif amendments:
        from formacad.eval import design_revisions as design_components

        relations = True
    elif grounding:
        from formacad.eval import design_attribution as design_components

        relations = True
    elif scope:
        from formacad.eval import design_references as design_components
    elif relations:
        from formacad.eval import design_pairs as design_components
    else:
        from formacad.eval import design_components

    answer_key = design_components.omitted_fields()
    matched = []
    for (case, row, decoded), expected in zip(fresh, design_components.records(), strict=True):
        if (case.text, case.target, case.issue) != (
            expected["text"],
            expected["target"],
            expected["issue"],
        ):
            raise ValueError("misaligned component pair")
        if case.issue == ("omission" if relations else "missing"):
            matched.append((row, decoded, "missing-" + answer_key[expected["pair"]]))
    if len(matched) != len(answer_key) or len(matched) != (
        96 if amendments or retention or subwords else 64 if relations else 72
    ):
        raise ValueError("incomplete omission panel")
    totals = {
        k: sum(row[k] for row, _, _ in matched)
        for k in ("tokens", "unknown", "prior_tokens", "prior_unknown")
    }
    totals.update(attempts=len(matched), arms={})
    for arm in arms:
        by_seed = [0] * len(matched[0][1][arm])
        named = 0
        for _, decisions, answer in matched:
            for i, proposal in enumerate(decisions[arm]):
                if proposal.program is None and proposal.reason.startswith("missing-"):
                    named += 1
                    by_seed[i] += proposal.reason == answer
        exact = sum(by_seed)
        totals["arms"][arm] = dict(
            n=len(matched) * len(by_seed),
            exact=exact,
            by_seed=by_seed,
            named=named,
            wrong=named - exact,
        )
    return totals


def _twins(fresh, arms, *, scope=False, grounding=False):
    """Both target graphs and both exchanged values must follow the labels."""
    if grounding:
        from formacad.eval import design_attribution as challenge
    elif scope:
        from formacad.eval import design_references as challenge
    else:
        from formacad.eval import design_pairs as challenge

    complete = fresh[::2]
    stats = {}
    for family, other in (("shaft", "shell"), ("planter", "floor")):
        swaps = [
            (complete[a], complete[b])
            for a, b in challenge.swaps()
            if complete[a][0].family == family
        ]
        expected = 48 if family == "shaft" else 24
        if len(swaps) != expected:
            raise ValueError("unexpected twin count")
        stats[family] = {}
        for arm in arms:
            n = both = exchanged = 0
            for left, right in swaps:
                for x, y in zip(left[2][arm], right[2][arm], strict=True):
                    n += 1
                    both += x.program == left[0].target and y.program == right[0].target
                    exchanged += all(
                        p.program is not None
                        and p.program.ops == case.target.ops
                        and all(
                            p.program.values[k] == case.target.values[k] for k in ("wall", other)
                        )
                        for p, case in ((x, left[0]), (y, right[0]))
                    )
            stats[family][arm] = dict(n=n, both=both, exchanged=exchanged)
    return stats


def recount(
    root,
    previous,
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
    from scripts import dialogue_benchmark as study

    read = private_io.read_unique
    if sum((grounding, scope, amendments, retention, subwords)) > 1:
        raise ValueError("select only one study")
    relations = relations or scope or grounding or amendments or retention or subwords
    bindings = bindings or relations
    options = dict(
        bindings=bindings,
        relations=relations,
        scope=scope,
        grounding=grounding,
        amendments=amendments,
        retention=retention,
        subwords=subwords,
    )
    cases = list(study.panel(**options))
    boundary = (
        5208
        if subwords
        else 4824
        if retention
        else 4440
        if amendments
        else 4056
        if grounding
        else 3672
        if scope
        else 3288
        if relations
        else 2904
        if bindings
        else 2520
    )
    arms = (
        study.SCOPE_ARMS
        if scope
        else study.RELATION_ARMS
        if relations
        else study.BINDING_ARMS
        if bindings
        else study.ARMS
    )
    if len(cases) != boundary + 384 or any(
        (c.split == "fresh") != (i >= boundary) for i, c in enumerate(cases)
    ):
        raise ValueError("different panel boundary")
    _check(
        read(root / "protocol.json"),
        study.freeze(cases, models, previous, **options),
        "different protocol",
    )
    snapshot = study.snapshot(models, **options)
    _check(read(root / "snapshot.json"), snapshot, "changed model")
    saved = read(root / "review.json")
    policy = {k: saved[k] for k in ("votes", "threshold")}
    releases = [read(d / "release.json") for d in (previous, models)]
    if subwords:
        study.check_subword_pair(*releases)
    prior, vocab = (r["vocab"] for r in releases)
    prior_policy = None
    if bindings:
        from formacad.inspect import design_consensus

        # load() verifies review.json against the three earlier checkpoint
        # digests, schemas and seeds, without performing model inference.
        _, prior_words, locked = (
            design_consensus.load(previous, retention=True)
            if subwords
            else design_consensus.load(previous, amendments=True)
            if retention
            else design_consensus.load(previous, grounding=True)
            if amendments
            else design_consensus.load(previous, scope=True)
            if grounding
            else design_consensus.load(previous, bindings=not scope, relations=scope)
            if relations
            else design_consensus.load(previous)
        )
        _check(prior_words, prior, "wrong prior vocabulary")
        prior_policy = {k: locked[k] for k in ("votes", "threshold")}
    rows = read(root / "evidence.json")
    if relations:
        baseline = root / "controls.json"
        _check(read(root / "controls.sha256"), study.digest(baseline), "control digest mismatch")
        current = {"network", "review", "consensus", "no_owner", "no_issue"}
        if retention or subwords:
            current.add("source_roles")
        if scope:
            current.add("legacy_guard")
        for row, original in zip(rows, read(baseline), strict=True):
            _check(
                {k: v for k, v in row.items() if k not in current},
                original,
                "changed control or prior evidence",
            )
    development, fresh, challenge, reference_shafts = [], [], [], []
    recent = (
        "retention"
        if subwords
        else "revisions"
        if retention
        else "attribution"
        if amendments
        else "references"
    )
    for case, row in zip(cases, rows, strict=True):
        decoded, eligible = _review(
            case, row, arms, prior, vocab, policy, **options, prior_policy=prior_policy
        )
        if case.split == "fresh":
            fresh.append((case, row, decoded))
            challenge.append((case.target, eligible))
        else:
            development.append((case.target, eligible))
            if (
                (grounding or amendments or retention or subwords)
                and case.split == recent
                and case.family == "shaft"
                and case.target
            ):
                reference_shafts.append((case, row, decoded))
    selected = select_policy(development, bindings=bindings)
    _check(
        saved, dict(**selected, checkpoints=snapshot), "incorrect calibrated policy or checkpoints"
    )
    summary = read(root / "summary.json")
    _check(summary, study.summarize(cases, rows, **options), "summary mismatch")
    stats = _fresh(
        fresh,
        arms,
        summary,
        grounding=grounding,
        amendments=amendments,
        retention=retention,
        subwords=subwords,
    )
    if grounding or amendments or retention or subwords:
        if len(reference_shafts) != 96:
            raise ValueError("incomplete shaft regression panel")
        reference = summary["shaft_" + recent]["arms"]
        for arm in arms:
            _check(reference[arm], _counts(reference_shafts, arm), "different shaft totals")
    if bindings:
        stats["omissions"] = _omissions(
            fresh,
            arms,
            relations=relations,
            scope=scope,
            grounding=grounding,
            amendments=amendments,
            retention=retention,
            subwords=subwords,
        )
    if relations:
        if not (amendments or retention or subwords):
            stats["twins"] = _twins(fresh, arms, scope=scope, grounding=grounding)
        stats["gates"] = {
            "raw_per_family": all(
                min(summary[f]["arms"]["network"]["by_seed"]) >= 0.9 * summary[f]["attempts"]
                for f in ("shaft", "ring", "plate", "planter")
            ),
            "no_wrong_vote": all(
                summary[k]["arms"]["consensus"]["wrong"] == 0 for k in ("complete", "negative")
            ),
            "positive_vote_interval": summary["complete"]["comparisons"][
                "consensus-previous_consensus"
            ]["ci"][0]
            > 0,
            "nonincreasing_raw_negative_errors": summary["negative"]["arms"]["network"]["wrong"]
            <= summary["negative"]["arms"]["previous"]["wrong"],
            **{
                "gain_" + k: summary[k]["arms"]["consensus"]["exact"]
                > summary[k]["arms"]["previous_consensus"]["exact"]
                for k in (
                    "shaft_dialogue",
                    "shaft_components",
                    "shaft",
                    *(
                        ["shaft_pairs"]
                        if scope or grounding or amendments or retention or subwords
                        else []
                    ),
                    *(
                        ["shaft_references"]
                        if grounding or amendments or retention or subwords
                        else []
                    ),
                    *(["shaft_attribution"] if amendments or retention or subwords else []),
                    *(["shaft_revisions"] if retention or subwords else []),
                    *(["shaft_retention"] if subwords else []),
                )
            },
        }
    stats["development_curve"] = policy_curve(development)
    stats["fresh_curve"] = policy_curve(challenge)
    stats.update(vocab=[len(prior), len(vocab)], policy=selected)
    return stats, summary


def dimension_tables(
    stats,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    """Markdown field tables over fresh complete requests only."""
    if relations or scope or grounding or amendments or retention or subwords:
        old, new = (
            ("Gen-73", "Gen-74")
            if subwords
            else ("Gen-72", "Gen-73")
            if retention
            else ("Gen-71", "Gen-72")
            if amendments
            else ("Gen-70", "Gen-71")
            if grounding
            else ("Gen-69", "Gen-70")
            if scope
            else ("Gen-68", "Gen-69")
        )
        raw = {**_METHODS, "previous": old, "network": new}
        votes = {
            "transfer": _METHODS["transfer"],
            "directed": "Direction retrieval",
            "converted": "Fit + direction retrieval",
            "parser": _METHODS["parser"],
            "previous_consensus": old + " vote",
            "consensus": new + " vote",
        }
        return "\n\n".join(
            (
                "#### Raw predictions and original controls",
                _dimension_ladder(stats, raw),
                "#### Voted drafts and controls for fit and direction",
                _dimension_ladder(stats, votes),
            )
        )
    methods = _METHODS
    if bindings:
        methods = {**methods, "previous": "Gen-67", "network": "Gen-68"}
    return _dimension_ladder(stats, methods)


def _dimension_ladder(stats, methods):
    group = stats["complete"]
    arms = group["arms"]
    names = sorted(arms["network"]["fields"])
    tables = []
    for start in range(0, len(names), 3):
        fields = names[start : start + 3]
        rows = [
            ["Text method", "Vocabulary at unknown rate"]
            + [f"{k} · exact, bound, MAE" for k in fields]
        ]
        rows.append(["---"] + ["---:"] * (len(fields) + 1))
        for rung, (arm, label) in zip("abcdef", methods.items(), strict=True):
            prior = arm in {"previous", "previous_consensus"}
            prefix = "prior_" if prior else ""
            rate = group[prefix + "unknown"] / group[prefix + "tokens"]
            values = [f"{rung} · {label}", f"{stats['vocab'][0 if prior else 1]} at {rate:.2%}"]
            for field in fields:
                counts = arms[arm]["fields"][field]
                mae = "—" if counts["mae"] is None else f"{counts['mae']:.4g}"
                values.append(f"{counts['exact']}/{counts['n']}, {counts['bound']}, {mae}")
            rows.append(values)
        tables.append("\n".join("| " + " | ".join(row) + " |" for row in rows))
    return "\n\n".join(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dimensions", action="store_true", help="print verified field tables")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-74 subword study")
    version.add_argument("--retention", action="store_true", help="Gen-73 balanced revisions")
    version.add_argument("--amendments", action="store_true", help="Gen-72 revision study")
    version.add_argument(
        "--grounding", action="store_true", help="audit the Gen-71 matched quantities study"
    )
    version.add_argument("--scope", action="store_true", help="audit the Gen-70 reference study")
    version.add_argument(
        "--relations", action="store_true", help="audit the Gen-69 component study"
    )
    version.add_argument("--bindings", action="store_true", help="audit the Gen-68 component study")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    options = dict(
        bindings=args.bindings,
        relations=args.relations,
        scope=args.scope,
        grounding=args.grounding,
        amendments=args.amendments,
        retention=args.retention,
        subwords=args.subwords,
    )
    stats, _ = recount(args.root, args.previous, args.models, **options)
    print(
        dimension_tables(stats, **options) if args.dimensions else json.dumps(stats, sort_keys=True)
    )


if __name__ == "__main__":
    main()
