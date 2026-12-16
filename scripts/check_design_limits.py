"""Frozen Gen-72/73/74 secondary diagnostic. Print aggregates only, with no fitting or tuning."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_limits
from formacad.inspect import design_consensus, design_scope
from formacad.kernel import design
from formacad.models import design_text
from scripts import check_readability


DIGEST = "e1a48b465e01008ab7b41f77019996cc9968489d2993de02b90c8a338c053557"
RELEASES = {"72": dict(amendments=True), "73": dict(retention=True)}


def panel():
    rows = design_limits.records()
    data = json.dumps(rows, sort_keys=True, default=lambda p: p.to_dict())
    if hashlib.sha256(data.encode()).hexdigest() != DIGEST:
        raise ValueError("changed secondary panel")
    for row in rows:
        if row["target"]:
            design.validate(row["target"])
        sentence = row["text"]
        # Lex the full text for vocabulary accounting even when parse must reject it.
        words = design_text.LEX.findall(
            design_text._normalize(sentence, clauses=True, bindings=True)
        )
        tokens = tuple(
            design_text.SPECIAL[2] if design_text.NUMBER.fullmatch(t) else t for t in words
        )
        characters, length = len(sentence) > 2048, len(tokens) > design_text.INFERENCE_LIMIT
        if (characters, length) != (row["arm"] == "over_chars", row["arm"] == "over_tokens"):
            raise ValueError("unexpected input bounds")
        try:
            request = design_text.parse(
                sentence, clauses=True, bindings=True, limit=design_text.INFERENCE_LIMIT
            )
        except ValueError as exc:
            if not (characters or length) or str(exc) != (
                "provide a nonempty, short request" if characters else "request exceeds token limit"
            ):
                raise
            request = None
        else:
            if characters or length or tokens != request.tokens:
                raise ValueError("unexpected acceptance or truncation")
        row.update(request=request, tokens=tokens)
    return rows


def check_overlap(rows, examples, requests):
    prompts = {row["text"] for row in rows}
    anchors = {
        str(next(iter(row["target"].values.values()))) for row in rows if row["arm"] == "short"
    }
    if len(anchors) != 48:
        raise ValueError("expected independent anchors")
    for example, request in zip(examples, requests, strict=True):
        target = example.target
        if (
            example.text in prompts
            or anchors.intersection(request.numbers)
            or (target and anchors.intersection(map(str, target.values.values())))
        ):
            raise ValueError("training prompt, literal or target anchor overlaps secondary panel")


def preflight(rows, *, subwords=False):
    # Expensive release regeneration is separate from replay. No model is loaded.
    from scripts import train_assemblies

    def check(options):
        examples, requests, receipt = train_assemblies.release(**options)
        check_overlap(rows, examples, requests)
        return dict(count=len(examples), digest=receipt["digest"], overlaps=0)

    if subwords:
        # The two versions have identical ordered texts, labels and graphs.
        return {"74": check(dict(subwords=True))}
    return {gen: check(options) for gen, options in RELEASES.items()}


def _inputs(group, vocabulary):
    lengths = [len(row["tokens"]) for row in group]
    unknown = [sum(t not in vocabulary for t in row["tokens"]) for row in group]
    return dict(
        cases=len(group),
        rejected=sum(row["request"] is None for row in group),
        tokens=sum(lengths),
        token_range=[min(lengths), max(lengths)],
        character_range=[min(len(r["text"]) for r in group), max(len(r["text"]) for r in group)],
        unknown=sum(unknown),
        rows_with_unknown=sum(n > 0 for n in unknown),
    )


def _counts(pairs):
    return dict(
        attempts=len(pairs),
        exact=sum(p == target for p, target in pairs),
        wrong=sum(p is not None and p != target for p, target in pairs),
        abstained=sum(p is None for p, target in pairs),
    )


def _paired(left, right):
    """Match the same drawing and replica. Abstaining is correct only on unsupported."""
    counts = Counter()
    for (a, x), (b, y) in zip(left, right, strict=True):
        counts[
            "both" if a == x and b == y else "lost" if a == x else "gained" if b == y else "neither"
        ] += 1
        counts["unchanged_wrong_draft"] += int(b is not None and a == b and b != y)
    return {k: counts[k] for k in ("both", "lost", "gained", "neither", "unchanged_wrong_draft")}


@torch.inference_mode()
def measure(rows, models, vocab, policy, reviewer):
    accepted = [row for row in rows if row["request"] is not None]
    decisions = {}
    for start in range(0, len(accepted), 24):
        check_readability.cool()
        chunk = accepted[start : start + 24]
        batch = [r["request"] for r in chunk]
        results = [design_text.predict(model, vocab, batch) for model in models]
        for row, trio in zip(chunk, zip(*results, strict=True), strict=True):
            voted = reviewer.decide(row["request"], trio, vocab, **policy)
            decisions[row["pair"], row["arm"]] = dict(
                raw=[p.program for p in trio], vote=[voted.program]
            )

    def results_for(group, method):
        return [
            (p, r["target"])
            for r in group
            if r["request"] is not None
            for p in decisions[r["pair"], r["arm"]][method]
        ]

    arms = {}
    paired = {}
    vocabulary = set(vocab)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"] == arm]
        arms[arm] = _inputs(group, vocabulary)
        for method in ("raw", "vote"):
            counts = _counts(results_for(group, method))
            counts["denominator"] = len(group) * (3 if method == "raw" else 1)
            counts["input_failures"] = counts["denominator"] - counts["attempts"]
            arms[arm][method] = counts
    for method in ("raw", "vote"):

        def matched(arm, family=None):
            group = [
                r for r in accepted if r["arm"] == arm and (not family or r["family"] == family)
            ]
            return results_for(group, method)

        pairs = {}
        for a, b in (
            ("short", "intro"),
            ("change", "intro_change"),
            ("short", "long"),
            ("intro", "unsupported"),
            ("intro", "intro_change"),
        ):
            pairs[a + "_to_" + b] = _paired(matched(a), matched(b))
        for family, change in design_limits.CHANGES.items():
            baseline, edited = matched("intro", family), matched("intro_change", family)
            pairs[change] = dict(_paired(baseline, edited), edited=_counts(edited))
        paired[method] = pairs
    return dict(vocab=len(vocab), policy=policy, arms=arms, paired=paired)


def run(rows, previous, models, *, subwords=False):
    from formacad.inspect import design_measurements

    out = {}
    arms = (
        ("72", previous, design_scope),
        ("73", models, design_measurements),
    )
    if subwords:
        arms = (("73", previous, design_measurements), ("74", models, design_measurements))
        from scripts.dialogue_benchmark import check_subword_pair

        check_subword_pair(
            *(private_io.read_unique(p / "release.json") for p in (previous, models))
        )
    for gen, folder, reviewer in arms:
        options = dict(subwords=True) if gen == "74" else RELEASES[gen]
        nets, vocab, locked = design_consensus.load(folder, **options)
        policy = {k: locked[k] for k in ("votes", "threshold")}
        out[gen] = measure(rows, nets, vocab, policy, reviewer)
        out[gen]["checkpoints"] = locked["checkpoints"]
    return out


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subwords", action="store_true", help="Gen-73 vs Gen-74")
    parser.add_argument("previous", nargs="?", type=Path, help="previous model folder")
    parser.add_argument("models", nargs="?", type=Path, help="current model folder")
    parser.add_argument(
        "--preflight", action="store_true", help="check both synthetic releases only"
    )
    parser.add_argument(
        "--verify", type=Path, help="compare regenerated aggregates with saved JSON"
    )
    args = parser.parse_args()
    if (args.previous is None) != args.preflight or (args.models is None) != args.preflight:
        parser.error("provide both model folders or just --preflight")
    cases = panel()
    report = dict(panel=DIGEST, rows=len(cases), drawings=len({r["pair"] for r in cases}))
    report.update(
        preflight(cases, subwords=args.subwords)
        if args.preflight
        else run(cases, args.previous, args.models, subwords=args.subwords)
    )
    data = json.dumps(report, sort_keys=True, allow_nan=False)
    if args.verify and data != json.dumps(
        private_io.read_unique(args.verify), sort_keys=True, allow_nan=False
    ):
        raise ValueError("changed secondary aggregates")
    print(data)
