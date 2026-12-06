"""Create project-authored machining clauses, disjoint paired tests and a CPU checkpoint."""

import argparse
from decimal import Decimal
import hashlib
import itertools
import math
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from .seat import FIELDS, KINDS, ROLES, Network, parse
from .fixtures import write_rows, write_json

NAMES = dict(
    plate=["plate", "rectangular stock", "base plate", "flat plate"],
    counterbore=["counterbore", "counterbored hole", "flat shoulder counterbore"],
    taper=["countersink", "countersunk hole", "tapered countersink"],
    right_angle=["countersink 90 degrees", "90° countersunk hole"],
)
FRESH = dict(
    plate="rectangular slab",
    counterbore="flat seated counterbored opening",
    taper="conical countersunk opening",
    right_angle="conical countersunk opening at 90 degrees",
)
WORDS = dict(
    width=["width", "wide", "horizontal span"],
    depth=["depth", "deep", "vertical span"],
    thickness=["thickness", "thick", "stock height"],
    x=["X", "on X", "X coordinate"],
    y=["Y", "on Y", "Y coordinate"],
    diameter=["bore diameter", "through diameter", "pilot size"],
    mouth=["mouth diameter", "top diameter", "seat size"],
    recess=["recess depth", "seat depth", "cut depth"],
)
FRESH_WORD = dict(
    width="overall width",
    depth="overall depth",
    thickness="material thickness",
    x="abscissa X",
    y="ordinate Y",
    diameter="through opening",
    mouth="outer diameter",
    recess="shoulder depth",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def size(rng, v):
    cm = rng.random() < 0.18
    return (
        ("+" if rng.random() < 0.2 and v > 0 else "")
        + format(Decimal(v) / (10 if cm else 1), "f")
        + rng.choice([" ", " ", ""])
        + ("cm" if cm else "mm")
    )


def values(rng, kind, i):
    if kind == "plate":
        return dict(
            width=rng.randint(111, 150), depth=rng.randint(72, 100), thickness=rng.randint(12, 20)
        )
    v = dict(
        x=(-1 if i == 1 else 1) * rng.randint(21, 35),
        y=rng.randint(-19, 19),
        diameter=rng.randint(4, 8),
        mouth=rng.randint(11, 17),
    )
    if kind != "right_angle":
        v["recess"] = rng.randint(2, 6)
    return v


def clause(rng, kind, v, links, split):
    fresh = split == "wording"
    orders = list(itertools.permutations(FIELDS[kind]))
    reserved = orders[::3]
    fields = rng.choice(reserved if split == "order" else [o for o in orders if o not in reserved])
    fragments = []
    for f in fields:
        name = FRESH_WORD[f] if fresh else rng.choice(WORDS[f])
        if f in links:
            phrase = (
                f"repeat the preceding {name}"
                if fresh
                else rng.choice(
                    [
                        f"same {name} as previous",
                        f"reuse previous {name}",
                        f"{name} matching previous",
                        f"shared {name}",
                    ]
                )
            )
        else:
            number = size(rng, v[f])
            if fresh:
                phrase = f"set the {name} to {number}"
            elif name in ("wide", "deep", "thick", "on X", "on Y"):
                phrase = f"{number} {name}"
            else:
                phrase = rng.choice(
                    [
                        f"{name} {number}",
                        f"{name} of {number}",
                        f"{name}={number}",
                        f"{number} {name}",
                    ]
                )
        fragments.append(phrase)
    name = FRESH[kind] if fresh else rng.choice(NAMES[kind])
    text = (
        ("For the " if fresh else rng.choice(["", "Use a ", "Make a ", "Add a "]))
        + name
        + ", "
        + ", ".join(fragments)
    )
    words, mentions = parse(text + ". Plate width 80 mm depth 60 mm thickness 10 mm")[0]
    if [n for _, n in mentions] != [None if f in links else v[f] for f in fields]:
        raise ValueError("measurement drift")
    return dict(text=text, words=words, kind=kind, fields=list(fields))


def examples():
    rng = random.Random(457)
    for split, n in [("train", 4000), ("validation", 400)]:
        for i in range(n):
            kind = KINDS[i % 4]
            v = values(rng, kind, 1)
            links = {f for f in v if f in ("diameter", "mouth", "recess") and rng.random() < 0.32}
            yield dict(split=split, **clause(rng, kind, v, links, split))


def trials():
    rng = random.Random(834)
    for split in ["order", "wording"]:
        for i in range(48):
            stock = values(rng, "plate", 0)
            parts = [(clause(rng, "plate", stock, set(), split), {k: k for k in stock})]
            p = dict(stock)
            holes = []
            shared = i % 2 == 0
            links = set()
            for j, kind in enumerate([KINDS[1 + i % 3], KINDS[1 + (i // 3) % 3]], 1):
                v = values(rng, kind, j)
                if shared and j == 2:
                    links = [{"diameter"}, {"mouth"}, {"diameter", "mouth"}][(i // 2) % 3]
                    if "recess" in holes[0] and "recess" in v and i % 4 == 0:
                        links = links | {"recess"}
                refs = {f: holes[0][f] if f in links else f"h{j}_{f}" for f in v}
                p.update({refs[f]: value for f, value in v.items() if f not in links})
                holes.append(
                    dict(kind="counterbore" if kind == "counterbore" else "countersink", **refs)
                )
                parts.append((clause(rng, kind, v, links, split), refs))
            parts.insert(rng.randrange(3), parts.pop(0))
            field = (
                sorted(links)[i % len(links)]
                if links
                else ("diameter", "mouth", "recess" if "recess" in holes[0] else "diameter")[i % 3]
            )
            edited = holes[0][field]
            request = dict(parameters=p, holes=holes, edits=[{edited: p[edited] + 0.5}])
            yield dict(
                id=f"{split}{i:03}",
                split=split,
                shared=shared,
                prompt=". ".join(c["text"] for c, _ in parts) + ".",
                request=request,
                bindings=[refs[f] for c, refs in parts for f in c["fields"]],
            )


def train(root):
    start = time.monotonic()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(71)
    rng = random.Random(71)
    rows = list(examples())
    write_rows(root / "trials.jsonl", list(trials()))
    write_rows(root / "clauses.jsonl", rows)
    vocab = {"@": 2, "#": 3}
    for w in sorted({w for r in rows if r["split"] == "train" for w in r["words"]} - vocab.keys()):
        vocab[w] = len(vocab) + 2
    groups = {"train": [], "validation": []}
    for r in rows:
        it = iter(r["fields"])
        groups[r["split"]].append(
            (
                [vocab.get(w, 1) for w in r["words"]],
                KINDS.index(r["kind"]),
                [ROLES.index(next(it)) if w in ("@", "#") else -100 for w in r["words"]],
            )
        )
    net = Network(len(vocab) + 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    history = []
    best = math.inf
    for epoch in range(18):
        losses = {}
        for split, group in groups.items():
            fit = split == "train"
            if fit:
                rng.shuffle(group)
            net.train(fit)
            total = 0.0
            with torch.set_grad_enabled(fit):
                for j in range(0, len(group), 96):
                    x, a, b = zip(*group[j : j + 96])
                    n = max(map(len, x))
                    op, roles = net(torch.tensor([t + [0] * (n - len(t)) for t in x]))
                    targets = torch.tensor([t + [-100] * (n - len(t)) for t in b])
                    loss = F.cross_entropy(op, torch.tensor(a)) + F.cross_entropy(
                        roles.flatten(0, 1), targets.flatten()
                    )
                    if fit:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(x)
            losses[split] = total / len(group)
        history.append(losses)
        if losses["validation"] < best:
            best = losses["validation"]
            torch.save(
                dict(schema=1, fields=FIELDS, vocab=vocab, weights=net.state_dict()),
                root / "seat.pt",
            )
    report = dict(
        history=history,
        selected_epoch=1 + min(range(len(history)), key=lambda i: history[i]["validation"]),
        seconds=time.monotonic() - start,
        parameters=sum(p.numel() for p in net.parameters()),
        threads=2,
        seed=71,
        counts={s: len(g) for s, g in groups.items()},
        hashes={k: digest(root / k) for k in ("seat.pt", "trials.jsonl", "clauses.jsonl")},
    )
    write_json(root / "training.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    train(p.parse_args().output)
