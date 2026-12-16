"""Secondary, aggregate-only phrase localization and matched one-seed comparison.

Run locally after the primary vote is locked. No target is sent into the model.
The evidence head predicts token boundaries separately from graph decoding.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_attribution
from formacad.inspect import design_consensus
from formacad.models import design_text as text
from scripts import check_readability, design_benchmark, dialogue_benchmark as study, train_design


def _number(request, span):
    if span is None:
        return None
    positions = [pos for pos in request.positions if span[0] <= pos <= span[1]]
    if len(positions) != 1:
        raise ValueError("evidence must contain one quantity")
    return positions[0]


def overlap(gold, predicted):
    """F1 over token positions. Equal literals at different locations do not match."""
    if predicted is None:
        return 0.0
    intersection = max(0, min(gold[1], predicted[1]) - max(gold[0], predicted[0]) + 1)
    return 2 * intersection / (gold[1] - gold[0] + predicted[1] - predicted[0] + 2)


def answer_key(rows, queries, *, source=design_attribution):
    result = {}
    for i, (row, q) in enumerate(zip(rows, queries, strict=True)):
        if not row.target or row.family != "shaft":
            continue
        phrases = source.spans(i // 2)
        offsets = text.align_phrases(row.text, q, phrases)
        if set(offsets) != set(row.target.values):
            raise ValueError("incomplete evidence")
        positions = {key: _number(q, pair) for key, pair in offsets.items()}
        if len(set(positions.values())) != 9:
            raise ValueError("expected nine distinct source positions")
        for key, pos in positions.items():
            value = text.copy_number(q, q.positions.index(pos), key)
            expected = row.target.values[key]
            if value != expected and not (key == "clearance" and value * 2 == expected):
                raise ValueError("phrase assigned to incorrect value")
        result[i] = offsets
    if len(result) != 96:
        raise ValueError("missing shaft descriptions")
    return result


def without_period(q, span):
    """Post-study sensitivity to the final period on a sentence-level cue."""
    if span is not None and q.tokens[span[1]] == ".":
        return (span[0], span[1] - 1)
    return span


def localization(q, gold, roles, endpoints=None):
    """Count all nine fields even when a graph was withheld.

    The role control uses the unadjusted highest field logit at a number token.
    A role assigned to several numbers has no unique source.
    """
    sources = defaultdict(list)
    for pos, index in zip(q.positions, roles[list(q.positions)].argmax(-1).tolist(), strict=True):
        sources[text.ASSEMBLY_ROLES[index]].append(pos)
    predicted = {} if endpoints is None else text.support_spans(q, endpoints[: len(q.tokens)])
    for key, true_span in gold.items():
        pos = _number(q, true_span)
        result = dict(attempted=1, unique_role=int(sources[key] == [pos]))
        if endpoints is not None:
            span = predicted.get(key)
            result.update(
                valid=int(span is not None),
                exact=int(span == true_span),
                gold_period=int(without_period(q, true_span) != true_span),
                exact_without_period=int(without_period(q, span) == without_period(q, true_span)),
                correct_number=int(_number(q, span) == pos),
                token_f1=overlap(true_span, span),
            )
        yield key, result


def _language(requests, vocab):
    tokens = [t for q in requests for t in q.tokens]
    return dict(
        vocabulary=len(vocab), tokens=len(tokens), unknown=sum(t not in vocab for t in tokens)
    )


@torch.inference_mode()
def measure(models, vocab, rows, queries, gold, *, evidence, prefix, saved):
    fields = defaultdict(Counter)
    graphs = defaultdict(Counter)
    reasons = defaultdict(Counter)
    batched = prefix + queries
    for seed, model in enumerate(models):
        for start in range(0, len(batched), 48):
            check_readability.cool()
            batch = batched[start : start + 48]
            i = start - len(prefix)
            out = text.forward_batch(model, batch, vocab, max(len(q.tokens) for q in batch))
            for j, proposal in enumerate(text.predictions(model, batch, out)):
                if i + j < 0:
                    continue
                row = rows[i + j]
                grade = design_benchmark.grade(proposal, row.target)
                if saved is not None and saved[i + j][seed] != grade:
                    raise ValueError("raw decision changed on replay")
                for group in ("complete", row.family) if row.target else ("negative", row.issue):
                    graphs[group].update(
                        n=1,
                        exact=int(grade["exact"]),
                        wrong=int(grade["returned"] and not grade["exact"]),
                    )
                if i + j not in gold:
                    continue
                reasons["shaft"][proposal.reason] += 1
                spans = out.endpoints[j] if evidence else None
                scores = list(localization(batch[j], gold[i + j], out.roles[j], spans))
                for key, counts in scores:
                    fields[key].update(counts)
                    fields["all"].update(counts)
                for metric in (
                    ("unique_role", "correct_number", "exact") if evidence else ("unique_role",)
                ):
                    graphs["all_nine"][metric] += int(all(r[metric] for _, r in scores))
                graphs["all_nine"]["n"] += 1
    language = {}
    for i, row in enumerate(rows):
        for group in ("complete", row.family) if row.target else ("negative", row.issue):
            language.setdefault(group, []).append(queries[i])
    return dict(
        fields=dict(fields),
        graphs=dict(graphs),
        reasons=dict(reasons),
        language={k: _language(group, vocab) for k, group in language.items()},
    )


def review_effects(records, rows, policy):
    """Post-study counts only. No raw draft leaves this diagnostic."""
    from scripts import check_dialogue

    groups = defaultdict(Counter)
    vetoes = defaultdict(Counter)
    for record, case in zip(records, rows, strict=True):
        raw = [check_dialogue.unpack(r, case.target) for r in record["network"]]
        reviewed = [check_dialogue.unpack(r, case.target) for r in record["review"]]
        baseline = check_dialogue.winner(raw, policy["votes"], policy["threshold"])
        final = check_dialogue.unpack(record["consensus"][0], case.target)
        for group in ("complete", case.family) if case.target else ("negative", case.issue):
            counts = groups[group]
            counts["requests"] += 1
            counts["with_correct_seed"] += int(any(r.program == case.target for r in raw))
            counts["unanimous_correct"] += int(all(r.program == case.target for r in raw))
            counts["raw_vote_exact"] += int(baseline == case.target)
            counts["raw_vote_wrong"] += int(baseline is not None and baseline != case.target)
            counts["reviewed_exact"] += int(final.program == case.target)
            counts["reviewed_wrong"] += int(
                final.program is not None and final.program != case.target
            )
            for x, y in zip(raw, reviewed, strict=True):
                if x.program is not None:
                    label = "correct" if x.program == case.target else "incorrect"
                    vetoes[group + "_" + label][y.reason] += 1
    return dict(counts=dict(groups), individual_reasons=dict(vetoes))


def run(previous, models, control, root):
    cases = study.panel(grounding=True)
    if study.freeze(cases, models, previous, grounding=True) != study.read(root / "protocol.json"):
        raise ValueError("changed primary experiment")
    if study.read(root / "review.json") != study.read(models / "review.json"):
        raise ValueError("expected the locked primary policy")
    old, prior, _ = design_consensus.load(previous, scope=True)
    current, vocab, _ = design_consensus.load(models, grounding=True)
    receipt = study.read(models / "release.json")
    if receipt["span_weight"] != 0.4:
        raise ValueError("missing main objective")
    disabled = train_design.verify(
        control,
        {**receipt, "span_weight": 0.0},
        seeds=design_consensus.GROUNDING_SEEDS[:1],
        extended=True,
    )
    # The earlier arm ran straight through the boundary. Recreate its
    # last partial development batch, excluding the prefix from all scores.
    n = study.GROUNDING_DEV
    prefix = study.queries(cases[n - n % 48 : n], bindings=True)
    records = study.read(root / "evidence.json")[n:]
    cases = cases[n:]
    queries = study.queries(cases, bindings=True)
    gold = answer_key(cases, queries)
    result = {
        label: measure(
            networks,
            words,
            cases,
            queries,
            gold,
            evidence=enabled,
            prefix=prefix if label == "previous" else [],
            saved=[r[label] for r in records] if label in ("previous", "network") else None,
        )
        for label, networks, words, enabled in (
            ("previous", old, prior, False),
            ("network", current, vocab, True),
            ("seed_with", current[:1], vocab, True),
            ("seed_without", disabled, vocab, False),
        )
    }
    # Reconcile both raw totals to primary results with identical batching.
    summary = study.read(root / "summary.json")
    for group in ("complete", "negative", "shaft", "plate", "ring", "planter"):
        for arm in ("network", "previous"):
            recorded = summary[group]["arms"][arm]
            actual = result[arm]["graphs"][group]
            if any(recorded[key] != actual[key] for key in ("exact", "wrong")):
                raise ValueError("fresh decision count changed")
    result["review_effects"] = review_effects(records, cases, study.read(root / "review.json"))
    return result


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "control", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.previous, args.models, args.control, args.root), allow_nan=False))
