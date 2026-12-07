"""Train on synthetic dialogues only. Replay frozen fits and print aggregate evidence."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from formacad.data import dialogs, human_dialogs
from formacad.data.private_io import private_output, read_unique, study_results
from formacad.inspect.dialog import preview, veto
from formacad.kernel import axial_program
from formacad.models import dialog

SEEDS = (5201, 5202)
LEVELS = (0, 0.5, 0.75, dialog.CUTOFF, 0.95, 1)


def vocabulary(train, rows, history):
    def words(panel):
        return re.findall(
            r"\w+",
            " ".join(
                text for row in panel for text in row["turns"][0 if history else 1 :]
            ).casefold(),
        )

    known = set(words(train))
    tokens = words(rows)
    unknown = sum(t not in known for t in tokens)
    return dict(
        training_words=len(known),
        tokens=len(tokens),
        unknown=unknown,
        word_oov=unknown / len(tokens),
        byte_values=256,
        byte_oov=0,
    )


def grams(turns):
    text = tuple(turns[0].casefold()) + (None,) + tuple(turns[1].casefold())
    counts = Counter(zip(text, text[1:], text[2:]))
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()}


def nearest(train, rows):
    bank = {}
    for row in train:
        bank.setdefault(tuple(row["turns"]), row["label"])
    vectors = [(grams(key), label) for key, label in bank.items()]
    for row in rows:
        query = grams(row["turns"])

        def similarity(item):
            return math.fsum(v * item[0].get(k, 0) for k, v in query.items())

        yield max(vectors, key=similarity)[1], 1.0


def interval(values):
    groups = np.asarray(values, dtype=float)
    means = np.random.default_rng(5210).choice(groups, (10000, len(groups))).mean(1)
    return dict(mean=float(groups.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def expected(row):
    label = row["label"]
    if label == "ask":
        return None
    source = row["program"]
    field = label[:-1]
    old = source[field]
    new = old + (1 if label[-1] == "+" else -1) * row["amount"]
    updated = {**source, field: new}
    if updated["through"]:
        updated["depth"] = updated["height"]
    return dict(field=field, from_mm=old, to_mm=new), updated


def reopen(program, cache, root):
    key = json.dumps(program, sort_keys=True, allow_nan=False)
    if key not in cache:
        try:
            axial_program.export(program, root / str(len(cache)))
            cache[key] = True
        except Exception:
            # A failed export remains in both the attempted and proposal denominators.
            cache[key] = False
    return cache[key]


def score(rows, predictions, cutoff, cache, root):
    grouped = defaultdict(list)
    proposed = wrong = withheld = needed = reopened = correct_reopened = 0
    for row, (label, confidence) in zip(rows, predictions, strict=True):
        target = expected(row)
        needed += target is None
        candidate = preview(row["program"], row["amount"], label, confidence, cutoff)
        if candidate is None:
            correct = target is None
            withheld += correct
        else:
            proposed += 1
            correct = (candidate["request"], candidate["proposed"]) == target
            wrong += not correct
            passed = reopen(candidate["proposed"], cache, root)
            reopened += passed
            correct_reopened += passed and correct
        grouped[row["group"]].append(int(correct))
    n = len(rows)
    values = [sum(group) / len(group) for group in grouped.values()]
    positions = np.array(list(grouped.values()))
    return dict(
        attempted=n,
        exact=proposed - wrong + withheld,
        proposals=proposed,
        wrong=wrong,
        required_withholds=needed,
        correct_withholds=withheld,
        coverage=proposed / n,
        risk=wrong / proposed if proposed else None,
        step_reopened=reopened,
        intended_and_reopened=correct_reopened,
        opposite_both=int(positions[:, :2].all(1).sum()),
        correct_by_position=positions.sum(0).tolist(),
    ), values


def arms(train, rows, models):
    yield "withhold", True, [("ask", 1.0)] * len(rows)
    yield "nearest", True, list(nearest(train, rows))
    turns = [r["turns"] for r in rows]
    for history in (True, False):
        name = "full" if history else "reply"
        yield (
            "rules_" + name,
            history,
            [(dialogs.rules(t if history else ["", t[1]]), 1.0) for t in turns],
        )
        for seed in SEEDS:
            model = dialog.load(models / f"{seed}-{history}.pt", history, seed=seed)
            predictions = []
            for start in range(0, len(rows), 32):
                predictions.extend(dialog.classify(model, turns[start : start + 32], history))
            yield f"{name}_{seed}", history, predictions
            if history:
                yield (
                    f"veto_{seed}",
                    history,
                    [
                        ("ask", 1.0) if veto(t[1]) else prediction
                        for t, prediction in zip(turns, predictions, strict=True)
                    ],
                )


def evaluate(train, rows, models, root):
    cache, results, evidence, scores = {}, {}, {}, {}
    for name, history, predictions in arms(train, rows, models):
        curve = {}
        for cutoff in LEVELS:
            point, values = score(rows, predictions, cutoff, cache, root)
            curve[str(cutoff)] = point
            if cutoff == dialog.CUTOFF:
                scores[name] = np.array(values)
        results[name] = dict(
            vocabulary=vocabulary(train, rows, history),
            curve=curve,
            exact_rate=interval(scores[name]),
        )
        evidence[name] = predictions
    paired = {
        f"full_{seed}_minus_{other}": interval(scores[f"full_{seed}"] - scores[other])
        for seed in SEEDS
        for other in (f"reply_{seed}", "nearest", "rules_full", "withhold")
    }
    return evidence, dict(
        groups=len(scores["withhold"]),
        arms=results,
        paired=paired,
        distinct_exports=len(cache),
        failed_exports=sum(not v for v in cache.values()),
    )


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def weights(models):
    # Tensor contents are stable across independent serializations.
    hashes = {}
    for seed in SEEDS:
        for history in (True, False):
            name = f"{seed}-{history}.pt"
            model = dialog.load(models / name, history, seed=seed)
            digest = hashlib.sha256()
            for tensor in model.state_dict().values():
                digest.update(tensor.numpy().tobytes())
            hashes[name] = digest.hexdigest()
    return hashes


def policy(models):
    root = Path(__file__).resolve().parents[1]
    files = (
        "eval/dialog.py",
        "models/dialog.py",
        "data/dialogs.py",
        "data/human_dialogs.py",
        "inspect/dialog.py",
        "inspect/review_edit.py",
        "kernel/axial_program.py",
    )
    return dict(
        weights=weights(models),
        cutoff=dialog.CUTOFF,
        code={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files},
    )


def freeze(root, binding):
    for index in range(human_dialogs.WRITERS):
        actual = human_dialogs.read(root, f"writer-{index + 1}.json")
        if fingerprint(actual) != fingerprint(human_dialogs.packet(index)):
            raise ValueError("freeze before collection")
    human_dialogs.write(root / "policy.json", binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--human", type=Path)
    parser.add_argument("--freeze-human", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = dialogs.cases("train")
    if args.freeze_human:
        if args.output or args.human or args.verify:
            parser.error("freeze requires only fitted models and blank packet directory")
        freeze(args.freeze_human, policy(args.models))
        return
    if args.output is None:
        if args.verify or args.human:
            parser.error("evaluation needs an output directory")
        private_output(args.models)
        for seed in SEEDS:
            for history in (True, False):
                dialog.fit(train, args.models / f"{seed}-{history}.pt", seed, history)
        return
    panels = {}
    metadata = {}
    if args.human:
        try:
            if human_dialogs.read(args.human, "policy.json") != policy(args.models):
                raise ValueError("changed study")
            panels["independent"], metadata = human_dialogs.checked(args.human)
        except Exception:
            parser.error("independent cohort incomplete or invalid")
    else:
        panels = {split: dialogs.cases(split) for split in ("validation", "test")}
    if not args.verify:
        private_output(args.output)
    evidence = dict(weights=weights(args.models), training=fingerprint(train))
    if args.human:
        evidence["reader"] = fingerprint(read_unique(args.human / "readback.json"))
        evidence["policy"] = fingerprint(policy(args.models))
    summary = dict(
        schema="formacad.dialog.study.v1",
        cohort=metadata,
        cutoff=dialog.CUTOFF,
        parameters=sum(p.numel() for p in dialog.Dialog().parameters()),
    )
    for split, rows in panels.items():
        with TemporaryDirectory(dir=args.output) as temp:
            predictions, summary[split] = evaluate(train, rows, args.models, Path(temp))
        evidence[split] = dict(panel=fingerprint(rows), predictions=predictions)
    study_results(args.output, evidence, summary, verify=args.verify)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
