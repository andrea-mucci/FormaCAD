"""Reconcile local raw predictions, measure obsolete numbers and compare paired losses.

This diagnostic runs after the main study. It never uses the additional
control checkpoints to select models or change the vote. Only aggregates leave
the process.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_revisions as panel
from formacad.inspect import design_consensus as consensus
from formacad.models import design_text as text
from scripts import check_dialogue, check_phrases, check_readability
from scripts import design_benchmark, dialogue_benchmark as study, train_design


def boundary(q, span):
    """Compare positions, ignoring one outer delimiter per side and a leading article."""
    if span is None:
        return None
    a, b = span
    delimiters = {",", ".", ";"}
    a += int(q.tokens[a] in delimiters)
    b -= int(q.tokens[b] in delimiters)
    if a <= b and q.tokens[a] in {"a", "an", "the"}:
        a += 1
    return (a, b) if a <= b else None


def focal(q, meta, target):
    """Return labels only used in scoring. Both literals in a withdrawal are void."""
    key = meta["field"]
    active = target.values[key]
    numbers = tuple(map(float, q.numbers))
    if len(set(numbers)) != len(numbers) or active not in numbers:
        raise ValueError("ambiguous number occurrence")
    old = meta["obsolete"]
    if old is not None and (old not in numbers or old == active):
        raise ValueError("inconsistent correction")
    earlier = (old,) if old is not None else ()
    return dict(
        key=key,
        active=active,
        old_first=old is not None and numbers.index(old) < numbers.index(active),
        superseded=earlier,
        withdrawn=(*earlier, active),
    )


def decision(proposal, target, info, change, roles=None):
    """Count a copied old literal even if it ended up on a different component."""
    graph = proposal.program
    values = graph.values if graph else {}
    field = info["key"]
    void = info["withdrawn"] if change == "withdrawn" else info["superseded"]
    counts = Counter(
        n=1,
        exact=int(graph == target),
        wrong=int(graph is not None and graph != target),
        targeted=int(
            change in {"ambiguous", "withdrawn"}
            and graph is None
            and proposal.reason == "missing-" + field
        ),
        wrong_field=int(
            change in {"ambiguous", "withdrawn"}
            and graph is None
            and proposal.reason.startswith("missing-")
            and proposal.reason != "missing-" + field
        ),
        focal_exact=int(
            bool(
                target and graph and target.ops == graph.ops and values.get(field) == info["active"]
            )
        ),
        stale=int(any(abs(v) in void for v in values.values())),
        stale_field=int(field in values and abs(values[field]) in void),
    )
    if roles is not None:
        counts["labelled_stale"] = int(any(roles[v] != "ignore" for v in void))
        counts["active_label"] = int(roles[info["active"]] == field)
    return counts


def _groups(i, info, meta, case):
    if i % 2:
        return "negative", meta["negative"]
    extra = ()
    if meta["kind"] == "corrected":
        extra = ("old_first" if info["old_first"] else "active_first",)
    return ("complete", case.family, meta["kind"], *extra)


def _phrase(q, expected, scores, spans, fields):
    predicted = text.support_spans(q, spans[: len(q.tokens)]) if spans is not None else {}
    all_correct = True
    for key, counts in check_phrases.localization(q, expected, scores, spans):
        if spans is not None:
            counts["equivalent"] = int(
                boundary(q, expected[key]) == boundary(q, predicted.get(key))
            )
        for name in (key, "all"):
            fields[name].update(counts)
        all_correct &= bool(counts["unique_role"])
    return all_correct


@torch.inference_mode()
def score_seed(model, vocab, cases, queries, prefix, gold, *, saved=None, endpoints=True):
    """Replay the same padding and batch boundaries as the primary experiment."""
    graphs = defaultdict(Counter)
    fields = defaultdict(Counter)
    combined = prefix + queries
    for start in range(0, len(combined), 48):
        check_readability.cool()
        batch = combined[start : start + 48]
        out = model(text.encode(batch, vocab, max(len(q.tokens) for q in batch)))
        for j, proposal in enumerate(text.predictions(model, batch, out)):
            i = start + j - len(prefix)
            if i < 0:
                continue
            q, case = batch[j], cases[i]
            if saved is not None and saved[i] != design_benchmark.grade(proposal, case.target):
                raise ValueError("raw prediction changed")
            meta = panel.metadata(i // 2)
            info = focal(q, meta, cases[i // 2 * 2].target)
            roles = {
                float(number): text.ASSEMBLY_ROLES[index]
                for number, index in zip(
                    q.numbers, out.roles[j, list(q.positions)].argmax(-1).tolist(), strict=True
                )
            }
            change = meta["negative"] if i % 2 else meta["kind"]
            counts = decision(proposal, case.target, info, change, roles)
            if i in gold:
                spans = out.endpoints[j] if endpoints else None
                counts["all_roles"] = int(_phrase(q, gold[i], out.roles[j], spans, fields))
            for group in _groups(i, info, meta, case):
                graphs[group].update(counts)
    if (
        graphs["complete"]["n"] != 192
        or graphs["negative"]["n"] != 192
        or fields["all"]["attempted"] != 864
    ):
        raise ValueError("incomplete replay")
    return dict(graphs=dict(graphs), fields=dict(fields))


def votes_and_language(rows, queries, cases, arm, vocabulary):
    results = defaultdict(Counter)
    language = defaultdict(list)
    for i, (row, q, case) in enumerate(zip(rows, queries, cases, strict=True)):
        (grade,) = row[arm]
        proposal = check_dialogue.unpack(grade, case.target)
        meta = panel.metadata(i // 2)
        info = focal(q, meta, cases[i // 2 * 2].target)
        change = meta["negative"] if i % 2 else meta["kind"]
        for group in _groups(i, info, meta, case):
            results[group].update(decision(proposal, case.target, info, change))
            language[group].append(q)
    return dict(
        vote=dict(results),
        language={
            k: check_phrases._language(requests, vocabulary) for k, requests in language.items()
        },
    )


def complete_reasons(rows, cases, raw, reviewed):
    """Count first individual review outcomes for exact drafts, separate from votes."""
    results = {}
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        if case.target is None:
            continue
        kind = panel.metadata(i // 2)["kind"]
        group = results.setdefault(kind, dict(raw=Counter(), reviewed_exact=Counter()))
        for proposal, decision in zip(row[raw], row[reviewed], strict=True):
            group["raw"][proposal["reason"]] += 1
            if proposal["exact"]:
                group["reviewed_exact"][decision["reason"]] += 1
    return results


def run(previous, models, control, root):
    cases = study.panel(amendments=True)
    if study.freeze(cases, models, previous, amendments=True) != study.read(root / "protocol.json"):
        raise ValueError("primary experiment changed")
    policy = study.read(root / "review.json")
    if policy != study.read(models / "review.json"):
        raise ValueError("unlocked models")
    old, prior, _ = consensus.load(previous, grounding=True)
    current, vocab, _ = consensus.load(models, amendments=True)
    receipt = study.read(models / "release.json")
    if not receipt.get("amendments") or receipt["span_weight"] != 0.4:
        raise ValueError("missing main objective")
    disabled = train_design.verify(
        control, {**receipt, "span_weight": 0.0}, seeds=consensus.AMENDMENT_SEEDS, extended=True
    )
    n = study.AMENDMENT_DEV
    prefix = study.queries(cases[n - n % 48 : n], bindings=True)
    rows = study.read(root / "evidence.json")[n:]
    cases = cases[n:]
    queries = study.queries(cases, bindings=True)
    gold = check_phrases.answer_key(cases, queries, source=panel)
    result = {}
    for arm, networks, words in (
        ("previous", old, prior),
        ("network", current, vocab),
        ("control", disabled, vocab),
    ):
        seeds = []
        merged = {k: defaultdict(Counter) for k in ("graphs", "fields")}
        for index, model in enumerate(networks):
            scores = score_seed(
                model,
                words,
                cases,
                queries,
                prefix if arm == "previous" else [],
                gold,
                saved=[r[arm][index] for r in rows] if arm != "control" else None,
                endpoints=arm != "control",
            )
            seeds.append(scores)
            for section, totals in merged.items():
                for group, counts in scores[section].items():
                    totals[group].update(counts)
        result[arm] = dict(**merged, seeds=seeds)
        if arm != "control":
            name = "consensus" if arm == "network" else "previous_consensus"
            result[arm].update(votes_and_language(rows, queries, cases, name, words))
            review = "review" if arm == "network" else "previous_review"
            result[arm]["complete_reasons"] = complete_reasons(rows, cases, arm, review)
    result["review_effects"] = check_phrases.review_effects(rows, cases, policy)
    return result


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "control", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.previous, args.models, args.control, args.root), allow_nan=False))
