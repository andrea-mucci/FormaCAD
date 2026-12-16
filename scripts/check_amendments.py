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
def score_seed(
    model,
    vocab,
    cases,
    queries,
    prefix,
    gold,
    *,
    saved=None,
    endpoints=True,
    source=panel,
    capture=None,
):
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
            if capture is not None:
                capture.append(proposal)
            meta = source.metadata(i // 2)
            info = focal(q, meta, cases[i // 2 * 2].target)
            roles = {
                float(number): text.ASSEMBLY_ROLES[index]
                for number, index in zip(
                    q.numbers, out.roles[j, list(q.positions)].argmax(-1).tolist(), strict=True
                )
            }
            change = meta["negative"] if i % 2 else meta["kind"]
            counts = decision(proposal, case.target, info, change, roles)
            if capture is not None:
                # The raw logit labels above exist even on refusals. The decoded
                # roles below reflect owner adjustment and only exist for drafts.
                counts["false_conflict"] = int(
                    case.target is not None and proposal.reason == "conflicting-instructions"
                )
                counts.update(
                    drafts=int(proposal.program is not None), decoded_stale=0, decoded_active=0
                )
                if proposal.program:
                    selected = dict(zip(map(float, q.numbers), proposal.roles, strict=True))
                    void = info["withdrawn"] if change == "withdrawn" else info["superseded"]
                    counts["decoded_stale"] = int(any(selected[v] != "ignore" for v in void))
                    counts["decoded_active"] = int(selected[info["active"]] == info["key"])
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


def votes_and_language(rows, queries, cases, arm, vocabulary, *, source=panel):
    results = defaultdict(Counter)
    language = defaultdict(list)
    for i, (row, q, case) in enumerate(zip(rows, queries, cases, strict=True)):
        (grade,) = row[arm]
        proposal = check_dialogue.unpack(grade, case.target)
        meta = source.metadata(i // 2)
        info = focal(q, meta, cases[i // 2 * 2].target)
        change = meta["negative"] if i % 2 else meta["kind"]
        for group in _groups(i, info, meta, case):
            results[group].update(decision(proposal, case.target, info, change))
            if source is not panel:
                results[group]["false_conflict"] += int(
                    case.target is not None and proposal.reason == "conflicting-instructions"
                )
            language[group].append(q)
    return dict(
        vote=dict(results),
        language={
            k: check_phrases._language(requests, vocabulary) for k, requests in language.items()
        },
    )


def complete_reasons(rows, cases, raw, reviewed, *, source=panel):
    """Count first individual review outcomes for exact drafts, separate from votes."""
    results = {}
    for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
        if case.target is None:
            continue
        kind = source.metadata(i // 2)["kind"]
        group = results.setdefault(kind, dict(raw=Counter(), reviewed_exact=Counter()))
        checks = row[reviewed] if reviewed else [None] * len(row[raw])
        for proposal, decision in zip(row[raw], checks, strict=True):
            group["raw"][proposal["reason"]] += 1
            if reviewed and proposal["exact"]:
                group["reviewed_exact"][decision["reason"]] += 1
    return results


def _validate_releases(releases):
    """Gen-71 and Gen-73 share seed IDs. Check the corpus and objective separately."""
    main = releases["network"]
    reference = releases["reference"]
    check_dialogue._check(
        releases["control"], {**main, "focus_weight": 0.0}, "unmatched Gen-73 control"
    )
    for key in (
        "count",
        "vocab",
        "length",
        "mask_rate",
        "inverse_weight",
        "weights",
        "owner_weight",
        "issue_weight",
    ):
        check_dialogue._check(main[key], reference[key], "unmatched Gen-71 comparison")
    for arm, count, vocab, grounded in (
        ("reference", 516_000, 540, 48_000),
        ("previous", 612_000, 604, 96_000),
        ("network", 516_000, 540, 56_000),
    ):
        r = releases[arm]
        if (
            not all(r.get(key) is True for key in ("bindings", "relations", "grounding"))
            or (r["count"], len(r["vocab"]), r["labels"]["grounded"]) != (count, vocab, grounded)
            or r.get("span_weight") != 0.4
            or r.get("retention", False) is not (arm == "network")
            or r.get("amendments", False) is not (arm == "previous")
            or r.get("focus_weight") != (0.15 if arm == "network" else None)
        ):
            raise ValueError(f"unexpected {arm} release")
    if main["length"] != 132 or reference["digest"] == main["digest"]:
        raise ValueError("unexpected fixed-capacity comparison")


def _retention_models(previous, models, control, reference, root):
    folders = dict(previous=previous, network=models, control=control, reference=reference)
    releases = {arm: study.read(path / "release.json") for arm, path in folders.items()}
    _validate_releases(releases)
    flags = dict(previous="amendments", network="retention", reference="grounding")
    result = {}
    for arm, folder in folders.items():
        receipt = releases[arm]
        seeds = consensus.AMENDMENT_SEEDS if arm == "previous" else consensus.GROUNDING_SEEDS
        # verify() binds each seed file to its claim, corpus, ordered vocabulary,
        # loss coefficients, model schema, tensor shapes and training schedule.
        nets = train_design.verify(folder, receipt, seeds=seeds, extended=True)
        identity = dict(
            seeds=list(seeds),
            count=receipt["count"],
            vocab=len(receipt["vocab"]),
            length=receipt["length"],
            schedule=train_design.schedule(receipt["count"]),
            span_weight=receipt["span_weight"],
            focus_weight=receipt.get("focus_weight"),
        )
        if arm != "control":
            _, vocab, lock = consensus.load(folder, **{flags[arm]: True})
            check_dialogue._check(vocab, receipt["vocab"], "changed model vocabulary")
            check_dialogue._check(
                lock["checkpoints"],
                {str(seed): study.digest(folder / f"{seed}.pt") for seed in seeds},
                "unbound calibrated weights",
            )
            params = {k: lock[k] for k in ("votes", "threshold")}
            if arm == "network":
                check_dialogue._check(
                    lock, study.read(root / "review.json"), "changed study policy"
                )
                check_dialogue._check(
                    lock["checkpoints"], study.read(root / "snapshot.json"), "changed study weights"
                )
            elif params != dict(votes=3, threshold=0.8):
                raise ValueError("unexpected Gen-71 or Gen-72 locked policy")
            identity["policy"] = params
        result[arm] = nets, receipt["vocab"], identity
    return result


def _retention_reviews(arm, trios, words, identity, cases, queries, rows, source):
    """Use only the original locked policies. Never calibrate or vote on the control."""
    from formacad.inspect import design_measurements, design_scope

    current = arm == "network"
    reviewer = design_measurements if current else design_scope
    records = []
    for trio, case, q, row in zip(trios, cases, queries, rows, strict=True):
        if len(trio) != 3:
            raise ValueError("expected three seeds")
        raw = [design_benchmark.grade(p, case.target) for p in trio]
        record = dict(raw=raw)
        records.append(record)
        if arm == "control":
            continue
        params = identity["policy"]
        record["checked"] = [
            design_benchmark.grade(reviewer.guard(q, p, words), case.target) for p in trio
        ]
        vote = reviewer.decide(q, trio, words, **params)
        record["voted"] = [design_benchmark.grade(vote, case.target)]
        if current:
            check_dialogue._check(
                [list(p.roles) for p in trio], row["source_roles"], "changed decoded source roles"
            )
            # Substitute only the older reviewer at the current locked threshold.
            scope = design_scope.decide(q, trio, words, **params)
            record["scope"] = [design_benchmark.grade(scope, case.target)]
        if arm in {"previous", "network"}:
            review = "review" if current else "previous_review"
            final = "consensus" if current else "previous_consensus"
            for actual, expected in (("raw", arm), ("checked", review), ("voted", final)):
                check_dialogue._check(record[actual], row[expected], f"changed {expected} evidence")

    report = dict(
        identity=identity,
        complete_reasons=complete_reasons(
            records, cases, "raw", None if arm == "control" else "checked", source=source
        ),
    )
    if arm != "control":
        report.update(votes_and_language(records, queries, cases, "voted", words, source=source))
    if current:
        report["scope_vote"] = votes_and_language(
            records, queries, cases, "scope", words, source=source
        )["vote"]
    return report


def run(previous, models, control, root, *, retention=False, reference=None):
    if retention != (reference is not None):
        raise ValueError("use --retention and --reference together")
    options = dict(retention=True) if retention else dict(amendments=True)
    cases = study.panel(**options)
    if study.freeze(cases, models, previous, **options) != study.read(root / "protocol.json"):
        raise ValueError("primary experiment changed")
    policy = study.read(root / "review.json")
    if policy != study.read(models / "review.json"):
        raise ValueError("unlocked models")
    if retention:
        from formacad.eval import design_retention as source

        arms = _retention_models(previous, models, control, reference, root)
        n = study.RETENTION_DEV
    else:
        source = panel
        old, prior, _ = consensus.load(previous, grounding=True)
        current, vocab, _ = consensus.load(models, amendments=True)
        receipt = study.read(models / "release.json")
        if not receipt.get("amendments") or receipt["span_weight"] != 0.4:
            raise ValueError("missing main objective")
        disabled = train_design.verify(
            control, {**receipt, "span_weight": 0.0}, seeds=consensus.AMENDMENT_SEEDS, extended=True
        )
        arms = dict(
            previous=(old, prior, None),
            network=(current, vocab, None),
            control=(disabled, vocab, None),
        )
        n = study.AMENDMENT_DEV
    prefix = study.queries(cases[n - n % 48 : n], bindings=True)
    rows = study.read(root / "evidence.json")
    if len(rows) != len(cases):
        raise ValueError("incomplete study evidence")
    rows = rows[n:]
    cases = cases[n:]
    queries = study.queries(cases, bindings=True)
    gold = check_phrases.answer_key(cases, queries, source=source)
    result = {}
    for arm, (networks, words, identity) in arms.items():
        seeds = []
        captures = []
        merged = {k: defaultdict(Counter) for k in ("graphs", "fields")}
        for index, model in enumerate(networks):
            captured = [] if retention else None
            scores = score_seed(
                model,
                words,
                cases,
                queries,
                prefix if arm == "previous" else [],
                gold,
                saved=[r[arm][index] for r in rows] if not retention and arm != "control" else None,
                endpoints=retention or arm != "control",
                source=source,
                capture=captured,
            )
            if retention:
                captures.append(captured)
            seeds.append(scores)
            for section, totals in merged.items():
                for group, counts in scores[section].items():
                    totals[group].update(counts)
        result[arm] = dict(**merged, seeds=seeds)
        if retention:
            result[arm].update(
                _retention_reviews(
                    arm, zip(*captures, strict=True), words, identity, cases, queries, rows, source
                )
            )
        elif arm != "control":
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
    parser.add_argument("--retention", action="store_true", help="Gen-73 balanced revision study")
    parser.add_argument("--reference", type=Path, help="calibrated Gen-71 directory for Gen-73")
    args = parser.parse_args()
    if args.retention != (args.reference is not None):
        parser.error("use --retention and --reference together")
    print(json.dumps(run(**vars(args)), allow_nan=False))
