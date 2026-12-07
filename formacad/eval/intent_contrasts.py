"""Controlled counterexamples for the frozen editor's text representation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from formacad.eval import language
from formacad.models import channel_edits, intent_encoder

# The initial instruction is pending. The identical follow-up authorizes it.
# Nothing has changed in the geometry between turns.
PENDING = ("open every channel all the way through", "seal every channel bottom")
FOLLOW_UP = "make the change"
LEXICAL = ("unblock every passage", "plug every passage")


def conditions():
    return {
        "explicit": tuple((text,) for text in PENDING),
        "unknown_verb": tuple((text,) for text in LEXICAL),
        "last_turn_only": tuple((FOLLOW_UP,) for _ in PENDING),
    }


def ceiling(groups):
    """Maximum empirical intent accuracy with the same observation for each phrase."""
    buckets = defaultdict(Counter)
    for action, texts in enumerate(groups):
        for text in texts:
            buckets[tuple(channel_edits.tokens(text))][action] += 1
    return sum(max(counts.values()) for counts in buckets.values()) / sum(map(len, groups))


def validate():
    old = {
        tuple(channel_edits.words(text))
        for prior in (intent_encoder.curriculum(), intent_encoder.LEGACY_REPLAY, language.PROBE)
        for group in prior
        for text in group
    }
    if any(tuple(channel_edits.words(t)) in old for t in (*PENDING, FOLLOW_UP, *LEXICAL)):
        raise ValueError("reused phrase")
    if [ceiling(groups) for groups in conditions().values()] != [1, 0.5, 0.5]:
        raise ValueError("changed representation")


def evaluate(root, *, legacy_registered_features=False):
    validate()
    result = {}
    for name, groups in conditions().items():
        report = language.score_groups(
            root, groups, legacy_registered_features=legacy_registered_features
        )
        row = report["results"][0]
        result[name] = dict(row, intent_ceiling=ceiling(groups))
    return dict(legacy_registered_features=True, synthetic=True, conditions=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--allow-legacy-priors", required=True, action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.study, legacy_registered_features=args.allow_legacy_priors)))
    except Exception:
        parser.exit(1, "Contrast replay failed. Check the historical study locally.\n")
