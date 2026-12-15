"""Audit Gen-67 evidence, calibration and paired results locally, without running models or CAD."""

import argparse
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


def select_policy(development):
    """Optimize exact returns under zero erroneous returns, with deterministic tie breaks."""
    options = []
    for votes in (2, 3):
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


def _requests(case, row, prior, vocab):
    if (case.split, case.family, case.issue) != (row["split"], row["family"], row["issue"]):
        raise ValueError("misaligned case")
    old = design_text.parse(case.text, limit=192)
    new = design_text.parse(case.text, limit=192, clauses=True)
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


def _review(case, row, arms, prior, vocab, policy):
    from formacad.inspect import design_consensus

    old, new = _requests(case, row, prior, vocab)
    decoded = {}
    for arm in arms:
        if len(row[arm]) != (3 if arm in _REPLICATED else 1):
            raise ValueError("incomplete decisions")
        decoded[arm] = [unpack(g, case.target) for g in row[arm]]
    for raw, final in zip(decoded["previous"], decoded["previous_review"], strict=True):
        checked = design_review.guard(old, raw, prior, extended=True)
        if cli.confirm_intent(old, checked) != final:
            raise ValueError("prior CLI disagreement")
    eligible = []
    for raw, final in zip(decoded["network"], decoded["review"], strict=True):
        if design_consensus.guard(new, raw, vocab, threshold=0.95) != final:
            raise ValueError("individual review disagreement")
        eligible.append(design_consensus.guard(new, raw, vocab, threshold=0))
    decision = design_consensus.decide(new, decoded["network"], vocab, **policy)
    if decision != decoded["consensus"][0] or decision.program != winner(eligible, **policy):
        raise ValueError("consensus disagreement")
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


def _fresh(rows, arms, summary):
    complete, negative = rows[::2], rows[1::2]
    for (yes, _, _), (no, _, _) in zip(complete, negative, strict=True):
        if yes.target is None or no.target is not None or yes.family != no.family:
            raise ValueError("invalid pair")
    result = {}
    groups = {"complete": complete, "negative": negative}
    for family in dict.fromkeys(case.family for case, _, _ in complete):
        groups[family] = [r for r in complete if r[0].family == family]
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


def recount(root, previous, models):
    from scripts import dialogue_benchmark as study

    read = private_io.read_unique
    cases = list(study.panel())
    if len(cases) != 2904 or any((c.split == "fresh") != (i >= 2520) for i, c in enumerate(cases)):
        raise ValueError("different panel boundary")
    _check(
        read(root / "protocol.json"), study.freeze(cases, models, previous), "different protocol"
    )
    snapshot = study.snapshot(models)
    _check(read(root / "snapshot.json"), snapshot, "changed model")
    saved = read(root / "review.json")
    policy = {k: saved[k] for k in ("votes", "threshold")}
    prior, vocab = (read(d / "release.json")["vocab"] for d in (previous, models))
    rows = read(root / "evidence.json")
    development, fresh, challenge = [], [], []
    for case, row in zip(cases, rows, strict=True):
        decoded, eligible = _review(case, row, study.ARMS, prior, vocab, policy)
        if case.split == "fresh":
            fresh.append((case, row, decoded))
            challenge.append((case.target, eligible))
        else:
            development.append((case.target, eligible))
    selected = select_policy(development)
    _check(
        saved, dict(**selected, checkpoints=snapshot), "incorrect calibrated policy or checkpoints"
    )
    summary = read(root / "summary.json")
    _check(summary, study.summarize(cases, rows), "summary mismatch")
    stats = _fresh(fresh, study.ARMS, summary)
    stats["development_curve"] = policy_curve(development)
    stats["fresh_curve"] = policy_curve(challenge)
    stats.update(vocab=[len(prior), len(vocab)], policy=selected)
    return stats, summary


def dimension_tables(stats):
    """Markdown field tables over fresh complete requests only."""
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
        for rung, (arm, label) in zip("abcdef", _METHODS.items(), strict=True):
            prior = arm == "previous"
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
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    stats, _ = recount(args.root, args.previous, args.models)
    print(dimension_tables(stats) if args.dimensions else json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
