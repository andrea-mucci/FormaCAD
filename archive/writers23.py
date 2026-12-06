"""Collect and score reviewed, independent test writers without updating weights."""

import argparse
import json
import os
from pathlib import Path

from . import cards20, geometry21_data, organic16 as o, unified22, unified22_eval as ev
from .organic16_mesh import check, targets


def kit():
    return (
        cards20.render("test")
        .replace(
            "Describe the change</h1>",
            "Describe the change</h1><p>Independent evaluation only. Participate only if you "
            "have never supplied training descriptions. Use a consistent anonymous alias.</p>",
        )
        .replace("training and evaluation.", "evaluation only.")
    )


def normalize(text):
    return " ".join(text.casefold().split())


def validate(batches, training):
    check(training and all(r["split"] == "train" for r in training), "need training exclusions")
    authors = {r["author"].casefold() for r in training}
    texts = {normalize(r["text"]) for r in training}
    check(all(b.get("split") == "test" for b in batches), "evaluation only")
    rows = cards20.validate(batches)
    for r in rows:
        check(r["author"].casefold() not in authors, "writer already contributed training data")
        check(normalize(r["text"]) not in texts, "wording reused from training")
    return rows


def score(rows, models):
    trials = []
    for model in models:
        batch = []
        for r in rows:
            before = r["before"]
            _, arrays = targets(geometry21_data.mesh(before))
            obs = before, cards20.operation(before), arrays
            batch.extend(ev.evaluate(model, obs, [(r["text"], r["target"])], "both"))
        trials.append(batch)
    return dict(
        writers=len({r["author"] for r in rows}),
        single=ev.summarize(trials[0]),
        agreement=ev.agreement(trials),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true")
    p.add_argument("--responses", type=Path, nargs="+")
    p.add_argument("--training", type=Path, nargs="+")
    p.add_argument("--weights", type=Path, nargs="+")
    p.add_argument(
        "--reviewed", help="Digest after checking all answers, consent and writer separation"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shared24", action="store_true", help="Evaluate Gen-24 checkpoints")
    a = p.parse_args()
    os.umask(0o077)
    if a.kit:
        check(
            not (a.responses or a.training or a.weights or a.reviewed or a.shared24),
            "kit takes only --output",
        )
        with a.output.open("x") as f:
            f.write(kit())
        return
    check(
        a.responses and a.training and a.weights, "need responses, training exclusions and weights"
    )
    training = [
        json.loads(line, object_pairs_hook=o.unique)
        for f in a.training
        for line in f.read_text().splitlines()
    ]
    batches = [json.loads(f.read_text(), object_pairs_hook=o.unique) for f in a.responses]
    rows = validate(batches, training)
    weights = [o.digest(f.read_bytes()) for f in a.weights]
    check(len(set(weights)) == len(weights), "duplicate checkpoint")
    digest = o.digest(json.dumps([rows, weights], sort_keys=True).encode())
    if a.reviewed is None:
        print(
            "Privately verify every instruction matches its image pair, consent, and independent authorship. Then rerun with --reviewed",
            digest,
        )
        return
    check(a.reviewed == digest, "review changed")
    loader = unified22.load
    if a.shared24:
        from . import unified24

        loader = unified24.load
    result = score(rows, [loader(f) for f in a.weights])
    with a.output.open("x") as f:
        json.dump(dict(result, review=digest, weights=weights), f, indent=2)


if __name__ == "__main__":
    main()
