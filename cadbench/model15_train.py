"""Reproduce the public section model using only procedural English examples."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import torch
from . import model15 as m

SEED = 1511
REPORT = m.ROOT / "results/gen15/sections.json"
# Independent heading and source descriptions encourage semantic matching.
NAMES = {
    "boss": "boss|post|stud|protrusion|raised pad|raised disk|raised feature|raised section|pad|stand off|projection|cylindrical boss|raised island",
    "hole": "hole|bore|round opening|drill hole|through bore|through hole|drilling|round cutout|circular aperture|round hole",
    "pocket": "pocket|recess|blind bore|blind hole|depression|cavity|blind pocket|counterbore recess|sunken disk",
    "rectangle": "rectangular window|rectangular aperture|rectangular cutout|rectangle|rectangular opening|rectangular hole|square cornered window|rectangular through hole|window|box cutout|rectangular cut",
    "slot_x": "slot|horizontal slot|x slot|slot along x|obround|horizontal obround|rounded slot|elongated slot|lengthwise slot|capsule slot|x aligned slot",
    "slot_y": "vertical slot|y slot|slot along y|vertical obround|upright slot|y aligned slot|vertical capsule slot|vertical rounded slot",
}
ADJ = ["round", "circular", "cylindrical", "small", "large", "central", ""]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]


def name(r, kind, plural=False):
    base = r.choice(NAMES[kind].split("|"))
    if plural:
        if base.endswith("y"):
            base = base[:-1] + "ies"
        elif base.endswith(("ss", "ch")):
            base += "es"
        else:
            base += "s"
    adj = r.choice(ADJ if kind in ("boss", "hole", "pocket") else ADJ[3:])
    return (adj + " " + base).strip()


def generate(n, *, held=False):
    r = Random(SEED + int(held))
    for _ in range(n):
        headings = []
        operations = []
        counts = []
        size = r.randint(3, 8)
        while len(headings) < size:
            kind = r.choice(m.KINDS)
            count = 2 if len(headings) + 1 < size and r.random() < 0.22 else 1
            prefix = (
                r.choice(["two ", "pair of ", "2 "]) if count == 2 else r.choice(["", "a ", "one "])
            )
            prefix = (
                r.choice(["machine ", "include "]) + prefix
                if held
                else r.choice(["", "add ", "make ", "form ", ""]) + prefix
            )
            heading = prefix + name(r, kind, count == 2)
            headings.extend([heading] * count)
            operations.extend([kind] * count)
            counts.extend([count] * count)
        refs = []
        for _ in range(3):
            # Select source labels before rendering the query. Every query
            # has a real distractor and can include unrelated intervening features.
            stop = r.randint(2, size - 1)
            candidates = sorted(r.sample(range(stop), r.randint(2, stop)))
            style = r.randrange(5)
            target = r.choice(candidates)
            if style == 0:
                description = ORD[candidates.index(target)] + " feature"
            elif style == 1:
                target = candidates[-1]
                description = (
                    r.choice(["last", "previous", "preceding", "most recent"]) + " feature"
                )
            else:
                kind = operations[target]
                matching = [j for j in candidates if operations[j] == kind]
                if len(matching) == 1:
                    prefix = r.choice(["", "other ", "earlier ", "previous ", "first "])
                elif r.random() < 0.5:
                    target = matching[0]
                    prefix = "first "
                else:
                    target = matching[-1]
                    prefix = r.choice(["last ", "previous ", "preceding ", "most recent "])
                description = prefix + name(r, kind)
            field = r.choice(
                ["diameter", "height", "width", "length", "y", "x", "depth", "position"]
            )
            template = (
                r.choice(["track the {} throughout edits", "take the {} as source"])
                if held
                else r.choice(
                    [
                        "match the {}",
                        "use the {}",
                        "copy {}",
                        "equal to the {}",
                        "link to {}",
                        "same " + field + " as {}",
                        "aligned with the {}",
                        "from the {}",
                        "follow {}",
                        "{}",
                    ]
                )
            )
            refs.append(
                dict(phrase=template.format(description), candidates=candidates, source=target)
            )
        yield dict(headings=headings, operations=operations, counts=counts, references=refs)


def vocab(rows):
    tokens = set()
    for row in rows:
        for text in row["headings"] + [r["phrase"] for r in row["references"]]:
            tokens.update(m.words(text))
    return {word: i + 1 for i, word in enumerate(sorted(tokens))}


def unexpanded(row):
    """Present each generated heading once, as the live section reader sees it."""
    result = {key: [] for key in ("headings", "operations", "counts")}
    j = 0
    while j < len(row["headings"]):
        for key in result:
            result[key].append(row[key][j])
        j += row["counts"][j]
    return result


@torch.inference_mode()
def evaluate(net, rows):
    x, y = m.batch(rows, net.vocab)
    pred = net.eval()(*x)
    scores = {}
    for key, logits, target in zip(("operation", "count", "reference"), pred, y, strict=True):
        good = logits.argmax(-1) == target
        mask = target != m.IGNORE
        scores[key] = dict(correct=int(good[mask].sum()), total=int(mask.sum()))
    # A distant pointer skips at least one later eligible candidate.
    far = (x[2] & (torch.arange(x[2].shape[-1]) > y[2].unsqueeze(-1))).any(-1)
    far &= y[2].ne(m.IGNORE)
    scores["earlier_than_latest_eligible"] = dict(
        correct=int(good[far].sum()), total=int(far.sum())
    )
    return scores


@torch.inference_mode()
def evaluate_generated(net, rows):
    scores = evaluate(net, rows)
    # The pointer consumes expanded instances. Also test both section heads
    # before expansion, so repeated group headings cannot reveal the count.
    ux, uy = m.batch([unexpanded(row) for row in rows], net.vocab)
    for key, logits, target in zip(
        ("heading_operation", "heading_count"), net(*ux)[:2], uy[:2], strict=True
    ):
        mask = target != m.IGNORE
        scores[key] = dict(
            correct=int((logits.argmax(-1) == target)[mask].sum()), total=int(mask.sum())
        )
    return scores


def train(path=m.WEIGHTS, report=REPORT, n=4096, epochs=12):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rows = list(generate(n))
    held = list(generate(512, held=True))
    net = m.Net(vocab(rows))
    x, y = m.batch(rows, net.vocab)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(n).split(64):
            pred = net(*(v[idx] for v in x))
            loss = m.objective(pred, [v[idx] for v in y])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        print(epoch + 1, round(loss.item(), 4), flush=True)
    m.save(net, path, private=False)
    results = dict(
        seed=SEED,
        epochs=epochs,
        training_rows=n,
        held_rows=len(held),
        split="New random designs and wrapper templates, shared procedural noun vocabulary. Supplied candidate sets. No geometry or human data.",
        parameters=sum(p.numel() for p in net.parameters()),
        sha256=sha256(Path(path).read_bytes()).hexdigest(),
        scores=evaluate_generated(m.load(path), held),
    )
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=m.WEIGHTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    train(path=args.output, report=args.report)
