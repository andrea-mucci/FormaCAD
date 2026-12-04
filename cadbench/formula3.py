"""Predict a typed multi-source expression over copied dimension mentions."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import torch
from torch import nn
from . import constraints2 as c
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/formula3.pt"
REPORT = ROOT / "results/gen3/formula.json"
SCALES = {"one": 1, "half": 0.5, "twice": 2, "quarter": 0.25, "third": 1 / 3}
LABELS = ["target"] + [s + k for k in [*SCALES, "copy", "offset"] for s in ["", "-"]]
UNITS = {"mm": 1, "cm": 10, "in": 25.4, "degrees": 1, "degree": 1, "deg": 1, "°": 1}
TOKEN = re.compile(
    rf"(?P<ref>\b{c.REF.pattern}\b)|(?P<offset>{c.NUM}\s*(?:degrees?\b|deg\b|°|mm\b|cm\b|in\b))|(?P<number>{c.NUM})|[a-z]+|\S"
)
BAD = re.compile(
    r"\b(?:not|never|without|except|ignore|instead|or|unless|if|approximately|either|roughly|maybe|between limits|maximum|minimum|square|squared|product|divide|divided|ratio|percent|modulo|round|rounded|absolute|negative|zero|nothing|triple|three|four|five|six|seven|eight|nine|ten)\b"
)


def clean(text):
    require(isinstance(text, str) and 0 < len(text) <= 600, "Supply one short formula.")
    s = " ".join(
        text.lower().strip().removesuffix(".").translate(str.maketrans("×−’", "*-'")).split()
    )
    s = re.sub(r"\b(feature|operation) (?:number|no) (\d+)", r"\1 \2", s)
    s = re.sub(r"\b([xy]) (?:position|location)\b", r"\1 coordinate", s)
    s = re.sub(r"\bmillimet(?:er|re)s?\b", "mm", s)
    return re.sub(r"\bcentimet(?:er|re)s?\b", "cm", s)


def candidate(text):
    if not isinstance(text, str) or not 0 < len(text) <= 600:
        return False
    s = clean(text)
    return len(c.REF.findall(s)) >= 3 or bool(
        re.search(r"\b(midpoint|average|mean|sum|difference|halfway|midway)\b", s)
        and c.REF.search(s)
    )


def lex(text):
    s = clean(text)
    require(not BAD.search(s), "Clarify the linear expression.")
    words = []
    items = []
    pending = None
    for m in TOKEN.finditer(s):
        word = m[0]
        if m["ref"]:
            items.append((len(words), "ref", c.reference(word), pending))
            pending = None
            word = "@ref"
        elif m["offset"]:
            require(pending is None, "Missing source after factor.")
            n = re.match(c.NUM, word)[0]
            unit = word[len(n) :].strip()
            items.append((len(words), "offset", c.number(n) * UNITS[unit], unit))
            word = "@offset"
        elif m["number"]:
            require(pending is None, "Unexpected second factor.")
            pending = c.number(word)
            require(0 < pending <= 1e6, "Use a positive numeric magnitude.")
            word = "@number"
        elif word in {",", ":"}:
            continue
        else:
            require(word in {"+", "-", "*", "="} or word.isalpha(), "Unsupported formula symbol.")
        words.append(word)
    require(pending is None and len(words) <= 128, "Incomplete or oversized formula.")
    require(
        3 <= sum(x[1] == "ref" for x in items) <= 9, "Name one target and two to eight sources."
    )
    require(sum(x[1] == "offset" for x in items) <= 1, "Use at most one offset.")
    # Reject unconsumed dimension names and products of dimensions. Only
    # numeric literals can multiply a named dimension using '*' or 'times'.
    for j, w in enumerate(words):
        if w in {"*", "times"}:
            require(
                j > 0 and words[j - 1] == "@number" and words[j + 1 : j + 2] == ["@ref"],
                "Only numeric multipliers are allowed.",
            )
        require(
            not re.fullmatch(c.FIELD + "|feature|operation|plate|parent|mm|cm|deg|degrees", w),
            "Incomplete dimension reference.",
        )
    require(
        words[-1] not in {"+", "-", "=", "plus", "minus", "and", "subtract", "add"},
        "Incomplete expression.",
    )
    return words, items


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 40, padding_idx=0)
        self.rnn = nn.GRU(40, 48, batch_first=True, bidirectional=True)
        self.output = nn.Linear(96, len(LABELS))

    def forward(self, x):
        return self.output(self.rnn(self.embed(x))[0])


def expression(text, items, labels):
    terms = []
    target = None
    offset = 0.0
    angle = None
    for (_, kind, value, extra), tag in zip(items, labels, strict=True):
        sign = -1 if tag.startswith("-") else 1
        k = tag.lstrip("-")
        require((kind == "offset") == (k == "offset"), "Unclear offset role.")
        if kind == "offset":
            offset = sign * value
            angle = extra in {"degree", "degrees", "deg", "°"}
            continue
        owner, field = value
        require((extra is not None) == (k == "copy"), "A numeric factor was omitted or invented.")
        if k == "target":
            require(target is None and type(owner) is int, "Name exactly one target feature.")
            target = (owner, field)
            continue
        scale = sign * (extra if k == "copy" else SCALES[k])
        terms.append(dict(source=owner, source_field=field, scale=scale))
    require(target is not None, "Missing target.")
    i, field = target
    require(angle is None or angle == (field in c.ANGLES), "Offset units do not match.")
    for t in terms:
        j = t["source"]
        require(type(j) is not int or 1 <= j < i, "Use earlier dimensions.")
        require(
            (t["source_field"] in c.ANGLES) == (field in c.ANGLES), "Inconsistent source units."
        )
    return dict(
        kind="linear",
        method="formula3",
        text=text,
        target=i,
        field=field,
        terms=terms,
        offset=offset,
    )


def batch(rows, vocab):
    width = max(len(words) for words, _, _ in rows)
    width = ((width + 7) // 8) * 8
    x = torch.zeros(len(rows), width, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (words, items, labels) in enumerate(rows):
        x[i, : len(words)] = torch.tensor([vocab.get(w, 1) for w in words])
        for (j, *_), label in zip(items, labels):
            y[i, j] = LABELS.index(label)
    return x, y


class Translator:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    @torch.inference_mode()
    def translate(self, text):
        words, items = lex(text)
        x, _ = batch([(words, items, [])], self.vocab)
        logits = self.model(x)[0, [j for j, *_ in items]]
        probs, ids = logits.softmax(-1).max(-1)
        require(float(probs.min()) >= 0.7, "Ambiguous formula. Spell out each signed term.")
        tags = [LABELS[i] for i in ids.tolist()]
        return expression(text, items, tags) | dict(tags=tags, confidence=float(probs.min()))


def load(path=WEIGHTS):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["labels"] == LABELS, "Incompatible formula vocabulary.")
    model = Net(len(state["vocab"]) + 2)
    model.load_state_dict(state["model"])
    return Translator(model, state["vocab"])


def evaluate(rows, parser):
    out = {}
    for r in rows:
        counts = out.setdefault(r["group"], Counter(n=0, correct=0, rejected=0, wrong=0))
        counts["n"] += 1
        text = r["text"]
        _, items = lex(text)
        expected = expression(text, items, r["labels"])
        try:
            pred = parser.translate(text)
        except ValueError:
            counts["rejected"] += 1
        else:
            counts["correct" if all(pred[k] == v for k, v in expected.items()) else "wrong"] += 1
    return out


def train():
    from .formula3_data import data
    import random

    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(7400)
    rng = random.Random(7400)
    rows = {k: data(k) for k in ("train", "validation", "test")}
    report = dict(
        seed=7400,
        torch=str(torch.__version__),
        data={
            k: dict(n=len(v), sha256=sha256(json.dumps(v, sort_keys=True).encode()).hexdigest())
            for k, v in rows.items()
        },
        history=[],
    )

    def prepare(r):
        words, items = lex(r["text"])
        expression(r["text"], items, r["labels"])
        return words, items, r["labels"]

    train_rows = list(map(prepare, rows["train"]))
    val = list(map(prepare, rows["validation"]))
    vocab = {
        w: i + 2 for i, w in enumerate(sorted({w for words, _, _ in train_rows for w in words}))
    }
    preserve = set(
        "@ref @number @offset + - * average averaged mean halfway midway midpoint sum difference half quarter third twice double plus minus less reduced increased subtracted subtract taken taking".split()
    )
    maskable = torch.tensor([False, False] + [w not in preserve for w in vocab])
    model = Net(len(vocab) + 2)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    optim = torch.optim.AdamW(model.parameters(), lr=0.006)
    loss = nn.CrossEntropyLoss()

    def batches(rs):
        ordered = sorted(rs, key=lambda r: (len(r[0]) + 7) // 8)
        return [batch(ordered[j : j + 128], vocab) for j in range(0, len(rs), 128)]

    checks = batches(val)
    best = math.inf
    for epoch in range(6):
        rng.shuffle(train_rows)
        bs = batches(train_rows)
        rng.shuffle(bs)
        model.train()
        for x, y in bs:
            # Train the unknown-word embedding on ordinary connective words.
            x[maskable[x] & (torch.rand(x.shape) < 0.32)] = 1
            optim.zero_grad()
            err = loss(model(x).transpose(1, 2), y)
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optim.step()
        model.eval()
        with torch.no_grad():
            total = count = exact = 0
            for x, y in checks:
                pred = model(x)
                n = int((y != -100).sum())
                total += float(loss(pred.transpose(1, 2), y)) * n
                count += n
                exact += int(((pred.argmax(-1) == y) | (y == -100)).all(1).sum())
        metric = total / count
        report["history"].append(dict(epoch=epoch + 1, loss=metric, exact=exact))
        print(report["history"][-1], flush=True)
        if metric < best:
            best = metric
            report["selected"] = epoch + 1
            torch.save(dict(model=model.state_dict(), vocab=vocab, labels=LABELS), WEIGHTS)
    report["test"] = evaluate(rows["test"], load())
    report["sha256"] = sha256(WEIGHTS.read_bytes()).hexdigest()
    report["seconds"] = time.monotonic() - start
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(report["test"])


if __name__ == "__main__":
    train()
