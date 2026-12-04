"""Validate private volunteer rows and train separate local-only intent or boundary weights."""

import argparse
import json
from pathlib import Path
import random
import re
import torch
from . import gen3, human4 as h, human4_source as source, segment3 as seg
from .hybrid_native import require

SCHEMA = "formacad.private.v1"
FIELDS = {
    "schema",
    "author",
    "layout",
    "task",
    "text",
    "label",
    "human_authored",
    "rights_confirmed",
    "consent_local_training",
}


def annotated(raw):
    parts = raw.split("|")
    require(
        2 <= len(parts) <= 17 and all(p.strip() for p in parts),
        "Mark every operation start after the first with |",
    )
    normalized = [gen3.normalize(p.strip()) for p in parts]
    text = " ".join(normalized)
    require(
        text == gen3.normalize(" ".join(p.strip() for p in parts)),
        "Use explicit dimensions on each operation",
    )
    starts = [len(" ".join(normalized[:i])) + 1 for i in range(1, len(parts))]
    ts = list(seg.tokens(text))
    # Ensure the supplied starts can be represented by the production decoder.
    require(
        seg.boundaries(ts, [10 if pos in starts else -10 for _, pos in ts]) == starts,
        "Unrepresentable boundary",
    )
    clauses = seg.partition(text, starts)
    return dict(text=text, starts=starts, clauses=clauses)


def validate(r):
    require(
        isinstance(r, dict) and set(r) == FIELDS and r["schema"] == SCHEMA,
        "Use the private training form",
    )
    require(
        all(r[k] is True for k in ["human_authored", "rights_confirmed", "consent_local_training"]),
        "Missing private training permission, rights or authorship",
    )
    for k in ("author", "layout"):
        require(
            isinstance(r[k], str) and re.fullmatch("[a-zA-Z0-9_-]{2,40}", r[k]),
            "Use anonymous alphanumeric codes",
        )
    text = r["text"]
    require(
        isinstance(text, str)
        and 5 <= len(text.strip()) <= 3000
        and not re.search(r"https?://|@|[\x00-\x08]", text, re.I),
        "Remove contact details and supply a short description",
    )
    if r["task"] == "segment":
        require(r["label"] == "", "Boundary rows have no intent label")
        return r | annotated(text)
    require(
        r["task"] == "intent"
        and isinstance(r["label"], str)
        and r["label"] in h.QUESTIONS
        and "|" not in text
        and any(h.grams(text)),
        "Invalid operation or empty description",
    )
    return r


def unique_object(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate field")
    return dict(pairs)


def collect(train, test):
    owners = {}
    seen = set()
    sets = {"train": [], "test": []}
    for split, paths in (("train", train), ("test", test)):
        for path in paths:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                require(len(line) <= 32000, "Oversized contribution")
                r = validate(json.loads(line, object_pairs_hook=unique_object))
                for k in ("author", "layout"):
                    key = (k, r[k].lower())
                    require(
                        owners.setdefault(key, split) == split,
                        "Contributor or layout appears on both sides",
                    )
                norm = " ".join(re.findall("[a-z0-9]+", r["text"].lower()))
                require(norm not in seen, "Duplicate wording")
                seen.add(norm)
                sets[split].append(r | dict(id=str(len(sets[split]))))
    require(all(sets.values()), "Supply independent train and test rows")
    require(
        len({r["task"] for v in sets.values() for r in v}) == 1,
        "Use separate batches for intent and segmentation",
    )
    return sets["train"], sets["test"]


def adapt(rows):
    # Keep the public vocabulary and all labels fixed. New lexical items map to UNK.
    parser = seg.load()
    net = parser.model.train()
    examples = []
    for r in rows:
        ts = list(seg.tokens(r["text"]))
        examples.append(
            ([parser.vocab.get(t, 1) for t, _ in ts], [int(p in r["starts"]) for _, p in ts])
        )
    rng = random.Random(h.SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0002)
    for _ in range(4):
        for x, y in seg.batches(examples, rng):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x), y, reduction="none"
            )[x != 0].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(vocab=parser.vocab, state=net.state_dict())


def score_intent(model, rows):
    predictions = [model.predict(r["text"]) for r in rows]
    return dict(
        correct=sum(p["label"] == r["label"] for p, r in zip(predictions, rows, strict=True)),
        offered=sum(p["offer"] for p in predictions),
        offered_correct=sum(
            p["offer"] and p["label"] == r["label"] for p, r in zip(predictions, rows, strict=True)
        ),
    )


def score_segments(model, rows):
    result = seg.assess(model, rows)
    result.pop("errors")
    return result


def train_local(train, test, out, repo=None):
    torch.set_num_threads(1)
    task = train[0]["task"]
    report = dict(scope="private local use only", task=task, train=len(train), test=len(test))
    if task == "segment":
        checkpoint = adapt(train)
        report["before"] = score_segments(seg.load(), test)
        model = seg.load()
        model.model.load_state_dict(checkpoint["state"])
        report["after"] = score_segments(model, test)
    else:
        require(repo is not None, "Supply the pinned CadQuery checkout for public intent replay")
        require(
            source.git(repo, "rev-parse", "--is-shallow-repository").strip() == b"false",
            "Use a full checkout",
        )
        expected = json.loads((h.OUT / "source.json").read_text())["rows"]
        public = source.records(repo)
        require(
            [r["text_sha256"] for r in public] == [r["text_sha256"] for r in expected],
            "Public source changed",
        )
        known = {" ".join(re.findall("[a-z0-9]+", r["text"].lower())) for r in public}
        require(
            not any(
                " ".join(re.findall("[a-z0-9]+", r["text"].lower())) in known for r in train + test
            ),
            "Do not copy public examples",
        )
        checkpoint = h.fit([r for r in public if r["split"] == "train"] + train)
        report["before"] = score_intent(h.load(), test)
        report["after"] = score_intent(h.Adviser(checkpoint), test)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.save(checkpoint, out / (task + ".pt"))
    (out / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument("--repo", type=Path)
    p.add_argument(
        "--output", type=Path, help="Omit for validation only. Use a fresh private directory."
    )
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirm labels, permissions and separation from existing evaluations were reviewed",
    )
    a = p.parse_args()
    train, test = collect(a.train, a.test)
    if a.output:
        require(a.reviewed, "Review private annotations and rights before fitting")
        print(train_local(train, test, a.output, a.repo))
    else:
        print("Validated", len(train), "training and", len(test), "test records")
