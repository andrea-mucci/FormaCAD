"""Frozen author-designed probe of the historical five-class editor. No fitting."""

import argparse
import json
from pathlib import Path

import torch

from formacad.data import fluted, observation_cache
from formacad.eval.feedback_scores import adapter
from formacad.eval.baselines import digest, verified_weights
from formacad.models import (
    channel_edits as edits,
    feedback_encoder,
    intent_encoder,
    channel_encoder,
)

# Two in-vocabulary permutations and two lexical shifts per intent.
PROBE = (
    (
        "remove every blind well bottom",
        "open every passage through",
        "pierce every blocked bore",
        "make all bores continuous",
    ),
    (
        "seal every through well",
        "close all through bore openings",
        "plug every outlet",
        "cap all the exits",
    ),
    (
        "open the next passage through",
        "remove the next blind well bottom",
        "pierce another blocked passage",
        "unseal a single bore",
    ),
    (
        "seal the last through bore opening",
        "close the last open well opening",
        "plug a single outlet",
        "cap the final through bore",
    ),
    (
        "adjust the next passage",
        "change the last bore",
        "modify the cavities",
        "revise this opening",
    ),
)


def vocabulary(groups):
    phrases = [edits.words(t) for g in groups for t in g]
    total = sum(map(len, phrases))
    unknown = sum(w not in edits.VOCAB for p in phrases for w in p)
    return dict(
        vocabulary=len(edits.VOCAB),
        tokens=total,
        unknown=unknown,
        token_oov=unknown / total,
        phrase_oov=sum(any(w not in edits.VOCAB for w in p) for p in phrases) / len(phrases),
    )


def validate():
    old = {
        tuple(edits.words(t))
        for groups in (intent_encoder.curriculum(), intent_encoder.LEGACY_REPLAY)
        for g in groups
        for t in g
    }
    new = [tuple(edits.words(t)) for g in PROBE for t in g]
    if len(set(new)) != 20 or old.intersection(new):
        raise ValueError("duplicate or reused probe")
    for group in PROBE:
        for text in group:
            edits.tokens(text)


def curve(rows):
    result = []
    for threshold in (0, 0.5, 0.75, 0.9, 0.95, 0.99, 1.01):
        acted = [wrong for confidence, wrong in rows if confidence >= threshold]
        result.append(
            dict(
                min_probability=threshold,
                attempted=len(rows),
                acted=len(acted),
                wrong=sum(acted),
                coverage=len(acted) / len(rows),
                risk=sum(acted) / len(acted) if acted else None,
            )
        )
    return result


@torch.inference_mode()
def evaluate(root, *, legacy_registered_features=False):
    if legacy_registered_features is not True:
        raise ValueError("The frozen cache contains historical simulator features")
    validate()
    return score_groups(root, PROBE, legacy_registered_features=True)


@torch.inference_mode()
def score_groups(root, prompts, *, legacy_registered_features=False):
    if legacy_registered_features is not True:
        raise ValueError("The frozen cache contains historical simulator features")
    verified_weights([root / f"study{i}" / "feedback.pt" for i in (1, 2)], root / "data")
    predictions = []
    for seed in (1, 2):
        batch = observation_cache.read(root / "fast" / str(seed), "test_noisy")
        if list(batch["ids"]) != list(range(10300000, 10300096)):
            raise ValueError("wrong split")
        path = root / f"study{seed}" / "feedback.pt"
        meta = torch.load(path, weights_only=True, map_location="cpu")
        if meta["hashes"]["cache"] != digest(root / "fast" / str(seed) / "manifest.json"):
            raise ValueError("Checkpoint and observation cache do not match")
        del meta
        net = feedback_encoder.load(path)
        predict, obs = adapter(net, batch, "cpu")
        counts = (3 * batch["planes"][:, -2:, 0, 0]).round().long().tolist()
        for action, group in enumerate(prompts):
            for text in group:
                tokens = edits.tokens(text)
                logits, states, *_ = predict(obs, torch.tensor([tokens] * len(obs)))
                prob, choices = logits.softmax(1).max(1)
                for index, count, state, choice, conf in zip(
                    batch["ids"],
                    counts,
                    states.argmax(1).tolist(),
                    choices.tolist(),
                    prob.tolist(),
                    strict=True,
                ):
                    truth = fluted.design(index)
                    layout = channel_encoder.STATES[state]
                    target = (truth["channels"], truth["through"])
                    expected = edits.target(action, *target)
                    proposal = edits.target(choice, *layout)
                    act = (
                        1 not in tokens
                        and tuple(reversed(count)) == tuple(layout)
                        and proposal != edits.ASK
                    )
                    wrong = act and (proposal != expected or tuple(layout) != target)
                    predictions.append(
                        (
                            1 in tokens,
                            choice == action,
                            conf if act else -1,
                            wrong,
                            expected != edits.ASK and not act,
                        )
                    )
    reports = []
    for subset in (None, False, True):
        rows = [r for r in predictions if subset is None or r[0] == subset]
        groups = [
            [t for t in g if subset is None or (1 in edits.tokens(t)) == subset] for g in prompts
        ]
        if not rows:
            continue
        reports.append(
            dict(
                subset={None: "all", False: "known", True: "unknown"}[subset],
                **vocabulary(groups),
                attempted=len(rows),
                raw_intent_correct=sum(r[1] for r in rows),
                missed_edits=sum(r[4] for r in rows),
                guarded=curve([(r[2], r[3]) for r in rows]),
            )
        )
    return dict(legacy_registered_features=True, results=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--legacy-registered-features",
        required=True,
        action="store_true",
        help="Acknowledge simulator-specific features in the frozen caches.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.study, legacy_registered_features=args.legacy_registered_features),
            allow_nan=False,
            indent=2,
        )
    )
