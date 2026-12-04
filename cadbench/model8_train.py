"""Train on rendered span annotations and optional reviewed private rows."""

import argparse
from pathlib import Path
from random import Random
import re

import torch
from torch.nn.functional import cross_entropy

from . import model8 as m, whole7 as w
from .whole7_train import save_atomic


def render(r, ops):
    unit = r.choice(["mm", "mm", "mm", "cm", "in"])
    explicit = r.random() < 0.4
    spans = {}
    args = []

    def mark(key, s):
        return f"[{key}:{s}]"

    def number(i, k):
        n = dict(
            width=132 if not i else 11,
            depth=72,
            thickness=10,
            length=14,
            diameter=10,
            height=5,
            recess=4,
            x=(-34, 34, 0)[i - 1],
            y=4,
        )[k] + r.randint(-2, 2)
        num = f"{n / float(w.MM[unit]):.4f}".rstrip("0").rstrip(".")
        args.append(dict(owner=i, field=k, link="copy", value=[num, unit]))
        key = w.name(i, k)
        return mark(key, num) + (" " + mark(key + "_unit", unit) if explicit else "")

    a, b, c = [number(0, k) for k in w.FIELDS["plate"]]
    plate = mark("plate", r.choice(["plate", "slab", "baseplate"]))
    dims = r.choice(
        [
            f"{a} x {b} x {c}",
            f"{a} by {b} by {c}",
            f"{a} wide, {b} deep and {c} thick",
            f"width {a} depth {b} thickness {c}",
        ]
    )
    if not explicit:
        if "thick" in dims:
            dims = dims.replace(c, c + " " + mark("unit", unit))
        else:
            dims += " " + mark("unit", unit)
    parts = [
        r.choice(
            [
                f"{plate} {dims}",
                f"Start with a {dims} {plate}",
                f"I need a {plate} measuring {dims}",
            ]
        )
    ]
    for i, op in enumerate(ops[1:], 1):
        noun = mark(
            f"f{i}", dict(hole="hole", rectangle="window", boss="boss", pocket="pocket")[op]
        )
        prefix = r.choice(["", "Please add a ", "I want a ", "Put a ", "Then make a ", "Next, a "])
        pos = r.choice(["at", "centered at", "with center"])
        if i > 1 and r.random() < 0.66:
            phrases = []
            keys = list(w.FIELDS[op])
            r.shuffle(keys)
            for k in keys:
                js = [j for j in range(1, i) if k in w.FIELDS[ops[j]] and (k != "x" or i == 2)]
                label = "depth" if k == "recess" else k
                if js and r.random() < 0.57:
                    j = r.choice(js)
                    neg = k == "x" or (k == "y" and r.random() < 0.28)
                    idx = ["", "first", "second"][j]
                    source = r.choice([f"feature {j}", "the " + idx])
                    if ops[1:i].count(ops[j]) == 1 and r.random() < 0.33:
                        source = "the " + dict(rectangle="window").get(ops[j], ops[j])
                    args.append(
                        dict(
                            owner=i,
                            field=k,
                            link=("opposite" if neg else "same") + str(j),
                            value=None,
                        )
                    )
                    key = w.name(i, k)
                    if neg:
                        phrase = r.choice(
                            [
                                label + " " + mark(key, f"opposite of {source}"),
                                mark(key, f"negate {source} {label} for its {label}"),
                            ]
                        )
                    else:
                        phrase = r.choice(
                            [
                                label + " " + mark(key, f"same as {source}"),
                                label + " " + mark(key, f"linked to {source}"),
                                mark(key, f"link its {label} to {source}"),
                                mark(key, f"lock the {op} {label} to {source} {label}"),
                            ]
                        )
                        if i == 2 and k == "y" and r.random() < 0.35:
                            phrase = "keep the two centers " + mark(key, "aligned in Y")
                    phrases.append(phrase)
                else:
                    v = number(i, k)
                    phrases.append(
                        r.choice([f"{label} {v}", f"{label} fixed at {v}", f"its {label} is {v}"])
                    )
            parts.append(prefix + noun + " " + r.choice([", ", " and ", ". ", " "]).join(phrases))
            continue
        vals = {k: number(i, k) for k in w.FIELDS[op]}
        x, y = vals["x"], vals["y"]
        xy = r.choice([f"({x},{y})", f"x {x} y {y}", f"x {x} and y {y}", f"({x}, {y})"])
        if op == "rectangle":
            a, b = vals["length"], vals["width"]
            size = r.choice(
                [f"{a} by {b}", f"{a} x {b}", f"{a} long and {b} wide", f"length {a} width {b}"]
            )
            noun = r.choice(["through ", "rectangular ", ""]) + noun
            body = r.choice(
                [
                    f"{size} {noun} {pos} {xy}",
                    f"{noun} {size} {pos} {xy}",
                    f"{noun} {pos} {xy}, {size}",
                ]
            )
        else:
            d = vals["diameter"]
            size = r.choice([f"diameter {d}", f"{d} across", f"{d} diameter"])
            if op == "hole":
                noun = r.choice(["through " + noun, noun, noun + " through"])
                body = r.choice(
                    [
                        f"{r.choice([d, size])} {noun} {pos} {xy}",
                        f"{noun} {size} {pos} {xy}",
                        f"{noun} {pos} {xy}, {size}",
                    ]
                )
            else:
                h = vals.get("height", vals.get("recess"))
                height = (
                    r.choice([f"height {h}", f"{h} high", f"standing {h} above the top"])
                    if op == "boss"
                    else r.choice([f"depth {h}", f"{h} deep"])
                )
                body = r.choice(
                    [
                        f"{size} {noun} {height} {pos} {xy}",
                        f"round {noun} {height} {pos} {xy}, {size}",
                        f"{noun} {size} and {height} {pos} {xy}",
                        f"{noun} {pos} {xy}, {size} {height}",
                        f"{noun} {height}, {size} {pos} {xy}",
                    ]
                )
        parts.append(prefix + body)
    raw = r.choice([". ", ", then ", "; ", " and "]).join(parts) + "."
    text = ""
    start = 0
    for match in re.finditer(r"\[(\w+):([^\]]+)\]", raw):
        key, value = match.groups()
        text += raw[start : match.start()]
        spans[key] = [len(text), len(text) + len(value)]
        text += value
        start = match.end()
    text += raw[start:]
    for arg in args:
        key = w.name(arg["owner"], arg["field"])
        spans[key] = (
            dict(value=spans[key], unit=spans.pop(key + "_unit") if explicit else spans["unit"])
            if arg["value"]
            else dict(link=spans[key])
        )
    spans.pop("unit", None)
    return dict(
        text=text, request=w.lower(dict(operations=ops, arguments=args))["request"], spans=spans
    )


def public_rows():
    r = Random(801)
    for _ in range(4800):
        yield render(r, ["plate", *r.choices(list(w.FIELDS)[1:], k=r.choice([2, 3]))])


def train(path, extra=(), epochs=10):
    torch.set_num_threads(3)
    torch.manual_seed(802)
    extra = list(extra)
    rows = [m.encode_row(row) for row in public_rows()]
    count = len(rows)
    rows.extend(m.encode_row(row) for row in extra)
    vocab = {t: i + 2 for i, t in enumerate(sorted({t for words, _ in rows for t in words}))}
    x = torch.zeros((len(rows), max(len(words) for words, _ in rows)), dtype=torch.long)
    y = torch.full((*x.shape, 2), -100, dtype=torch.long)
    for i, (words, labels) in enumerate(rows):
        x[i, : len(words)] = torch.tensor([vocab[t] for t in words])
        y[i, : len(words)] = torch.tensor(labels)
    net = m.Reader(len(vocab) + 2)
    print(sum(p.numel() for p in net.parameters()), len(rows), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(rows)).split(64):
            z = x[ids]
            # Randomly mask lexical items to expose the model to unfamiliar wording.
            z = z.masked_fill((torch.rand(z.shape) < 0.023) & z.ne(0), 1)
            heads = net(z)
            loss = sum(
                cross_entropy(head.transpose(1, 2), y[ids, :, j]) for j, head in enumerate(heads)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        history.append(round(sum(losses) / len(losses), 6))
        print(epoch + 1, history[-1], flush=True)
    save_atomic(
        dict(vocab=vocab, state=net.state_dict(), loss=history, synthetic=count, extra=len(extra)),
        Path(path),
    )
    m.load.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    train(p.parse_args().output)
