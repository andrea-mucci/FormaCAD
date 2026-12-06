"""Autoregressive CAD relationship translator with bounded typed numeric copies."""

import argparse
import hashlib
import json
import math
import random
import re
import time
import torch
from torch import nn
from torch.nn import functional as F

from . import gen_data as d
from .hybrid_native import require

WEIGHTS = d.ROOT / "weights/gen.pt"
ORD = "|".join(d.ORDINAL)
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?"
LEX = re.compile(
    rf"\b(?:feature|operation)\s*(?:number\s*)?#?\s*(\d+)\b|\b({ORD})\s+(?:feature|operation)\b|({NUMBER})\s*(mm|cm|inches|inch|in|millimeters?|millimetres?)\b|({NUMBER})|([a-z]+|[+*=\-])"
)
IGNORE = set(
    "a an the of its it that is to be this as for which was in by on with has having s at i you we would should must please".split()
)
MAX = 64


def tokenize(text, kind):
    require(
        kind in ("link", "selector") and isinstance(text, str) and len(text) <= 450,
        "Supply one short relationship.",
    )
    text = (
        text.lower()
        .replace("’", "'")
        .replace("×", "*")
        .replace("−", "-")
        .replace("centre", "center")
    )
    require(not re.search(r"[^a-z0-9\s#.,'/*=+\-]", text), "Unsupported relationship punctuation.")
    tokens = ["<" + kind + ">"]
    values = {}
    for m in LEX.finditer(text):
        n, ordinal, length, unit, factor, w = m.groups()
        if n or ordinal:
            label = "ref" + str(sum(k.startswith("ref") for k in values))
            values[label] = int(n) if n else d.ORDINAL.index(ordinal) + 1
            tokens.append(label)
        elif length or factor:
            parts = (length or factor).split("/")
            denom = float(parts[1]) if len(parts) == 2 else 1.0
            require(denom > 0, "Invalid fraction.")
            label = "distance" if length else "scalar"
            v = float(parts[0]) / denom
            if unit:
                v *= 10 if unit == "cm" else 25.4 if unit.startswith("in") else 1
            require(
                label not in values and math.isfinite(v) and 0 < v <= 1000,
                "Supply at most one positive scale and offset magnitude.",
            )
            values[label] = v
            tokens.append(label)
        elif w not in IGNORE:
            tokens.append(w)
    require(1 < len(tokens) <= MAX - 10, "Empty or excessive relationship.")
    return tokens + ["<go>"], values


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(192, 576)
        self.proj = nn.Linear(192, 192)
        self.a = nn.LayerNorm(192)
        self.b = nn.LayerNorm(192)
        self.ff = nn.Sequential(nn.Linear(192, 512), nn.GELU(), nn.Linear(512, 192))

    def forward(self, x):
        n, t, _ = x.shape
        q, k, v = self.qkv(self.a(x)).reshape(n, t, 3, 4, 48).permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(z.transpose(1, 2).reshape(n, t, 192))
        return x + self.ff(self.b(x))


class Model(nn.Module):
    def __init__(self, vocab, out):
        super().__init__()
        self.word = nn.Embedding(vocab, 192)
        self.pos = nn.Parameter(torch.randn(MAX, 192) * 0.18)
        self.blocks = nn.Sequential(*[Block() for _ in range(3)], nn.LayerNorm(192))
        self.head = nn.Linear(192, out)

    def forward(self, x):
        return self.head(self.blocks(self.word(x) + self.pos[: x.shape[1]]))


def tensors(rows, vocab, outputs):
    data = []
    for r in rows:
        words, _ = tokenize(r["text"], r["kind"])
        labels = r["tokens"] + ["<end>"]
        x = [vocab.get(w, 1) for w in words + labels[:-1]]
        y = [-100] * (len(words) - 1) + [outputs.index(w) for w in labels]
        data.append((x, y))
    return sorted(data, key=lambda pair: len(pair[0]))


def epoch(net, data, opt=None):
    net.train(opt is not None)
    batches = [data[i : i + 96] for i in range(0, len(data), 96)]
    if opt:
        random.shuffle(batches)
    loss = n = ok = 0
    with torch.set_grad_enabled(opt is not None):
        for b in batches:
            m = len(b[-1][0])
            x = torch.tensor([a + [0] * (m - len(a)) for a, _ in b])
            y = torch.tensor([a + [-100] * (m - len(a)) for _, a in b])
            if opt:
                # Mask incidental words, protecting program prefixes.
                mask = (torch.rand_like(x, dtype=torch.float) < 0.035) & (y == -100)
                x = x.masked_fill(mask, 1)
            out = net(x)
            cost = F.cross_entropy(out.flatten(0, 1), y.flatten(), reduction="sum")
            if opt:
                opt.zero_grad(set_to_none=True)
                (cost / y.ne(-100).sum()).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            loss += float(cost.detach())
            n += int(y.ne(-100).sum())
            ok += int(((out.argmax(-1) == y) | (y == -100)).all(1).sum())
    return dict(loss=loss / n, exact=ok, n=len(data))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(epochs, threads):
    start = time.monotonic()
    torch.set_num_threads(threads)
    torch.manual_seed(712)
    random.seed(712)
    rows = {k: list(d.data(k)) for k in ("train", "validation")}
    outputs = sorted({w for r in rows["train"] for w in r["tokens"]} | {"<end>"})
    words = {w for r in rows["train"] for w in tokenize(r["text"], r["kind"])[0]}
    vocab = {w: i + 2 for i, w in enumerate(sorted(words | set(outputs)))}
    sets = {k: tensors(v, vocab, outputs) for k, v in rows.items()}
    model = Model(len(vocab) + 2, len(outputs))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    report = dict(
        seed=712,
        threads=threads,
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        data={
            k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            for k, v in rows.items()
        },
        history=[],
    )
    best = math.inf
    WEIGHTS.parent.mkdir(exist_ok=True)
    print(report, flush=True)
    for i in range(1, epochs + 1):
        if i > epochs * 0.65:
            opt.param_groups[0]["lr"] = 0.0003
        row = dict(
            epoch=i,
            train=epoch(model, sets["train"], opt),
            validation=epoch(model, sets["validation"]),
        )
        report["history"].append(row)
        if row["validation"]["loss"] < best:
            best = row["validation"]["loss"]
            report["selected"] = i
            torch.save(
                dict(state=model.state_dict(), vocab=vocab, outputs=outputs, version=1), WEIGHTS
            )
        report.update(seconds=time.monotonic() - start, checkpoint_sha256=digest(WEIGHTS))
        (d.OUT / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(row, report["seconds"], flush=True)


SCALES = {"one": 1.0, "half": 0.5, "double": 2.0, "quarter": 0.25, "triple": 3.0}
STOP = re.compile(
    r"\b(?:not|no|never|except|without|instead|either|or|unless|maybe|possibly|approximately|roughly|independent|between|average|second tallest|second shortest|second widest|second narrowest)\b",
    re.I,
)


def clean(text):
    require(isinstance(text, str) and 0 < len(text) <= 450, "Supply one short relationship.")
    text = text.lower().replace("’", "'").replace("×", "*").replace("−", "-")
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\s+(feature|operation)\b", r"feature \1", text)
    text = re.sub(r"\b(?:one|a) third (?:of )?", "1/3 times ", text)
    text = re.sub(r"\b(?:three quarters|three fourths) (?:of )?", "3/4 times ", text)
    text = re.sub(
        r"\b([0-9./]+)\s*x(?=\s+(?:the|feature|parent|plate|its|operation)\b)", r"\1 times", text
    )
    require(
        not STOP.search(text) and "n't" not in text,
        "Clarify the ambiguous or unsupported relationship.",
    )
    require(
        not re.search(
            r"(?:/\s*(?:feature|parent|plate)|divided by|squared|\*\*|\b(?:sum|difference|product) of\b)",
            text,
        ),
        "Use a single source with a scale and an optional offset.",
    )
    # Only fractions written as one numeric literal are accepted. A slash
    # after a dimension would otherwise look like multiplication by its divisor.
    require(
        "/" not in re.sub(r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)/\d+(?![\d.])", "", text),
        "Use a fraction before the source dimension.",
    )
    return text


def decode(kind, tokens, values, words):
    """Validate a generated program, including complete consumption of numeric slots."""
    require(tokens and tokens[0] != "reject", "Please restate this relationship.")
    if kind == "selector":
        require(
            "and" not in words and len(set(words) & set(d.SELECTORS)) <= 1,
            "Specify one boss comparison.",
        )
        require(
            len(tokens) == 2 and tokens[0] == "select" and tokens[1] in d.SELECTORS and not values,
            "Specify one unambiguous relative boss.",
        )
        explicit = set(words) & set(d.SELECTORS)
        require(
            not explicit or tokens[1] in explicit,
            "The generated comparison conflicts with the written adjective.",
        )
        return dict(selector=tokens[1])
    require(len(tokens) == 7 and tokens[0] == "bind", "Expected a dimension relationship.")
    _, target, field, source, source_field, scale, sign = tokens
    require(
        target in ("ref0", "ref1") and target in values and field in d.FIELDS,
        "Name the target feature and dimension.",
    )
    require(
        source in ("parent", "plate", "ref0", "ref1")
        and source != target
        and source_field in (d.PLATE if source == "plate" else d.FIELDS),
        "Name the source feature and dimension.",
    )
    require(
        scale in (*SCALES, "scalar") and sign in ("zero", "add", "subtract"),
        "Unsupported arithmetic.",
    )
    explicit = {target}
    if source.startswith("ref"):
        explicit.add(source)
    if scale == "scalar":
        explicit.add(scale)
    if sign != "zero":
        explicit.add("distance")
    require(explicit == values.keys(), "Check the feature numbers, scale and offset.")
    i = values[target]
    j = values.get(source, source)
    require(
        1 <= i <= 16 and (isinstance(j, str) or 1 <= j < i),
        "Link to an earlier feature, parent or plate.",
    )
    require(
        source != "parent" or set(words) & {"parent", "supporting"}, "Name the parent explicitly."
    )
    require(
        source != "plate" or set(words) & {"plate", "stock", "base"}, "Name the plate explicitly."
    )
    # Reject unconsumed written arithmetic. This check never fills a generated slot.
    markers = set(words)
    require("and" not in markers, "Supply one relationship at a time.")
    for name, terms in (
        ("half", {"half"}),
        ("quarter", {"quarter"}),
        ("double", {"double", "twice"}),
        ("triple", {"triple"}),
    ):
        require(not markers & terms or scale == name, "Check the generated scale.")
    require(
        not markers & {"minus", "subtract", "decreased"} or sign == "subtract", "Check subtraction."
    )
    require(not markers & {"plus", "increased", "+"} or sign == "add", "Check addition.")
    require("-" not in markers or sign == "subtract", "Negative scales are unsupported.")
    scale_value = SCALES.get(scale, values.get("scalar"))
    offset = values.get("distance", 0.0) * (-1 if sign == "subtract" else 1)
    return dict(
        target=i, field=field, source=j, source_field=source_field, scale=scale_value, offset=offset
    )


class Translator:
    def __init__(self, checkpoint):
        require(checkpoint["version"] == 1, "Unknown relationship checkpoint.")
        self.vocab = checkpoint["vocab"]
        self.outputs = checkpoint["outputs"]
        self.model = Model(len(self.vocab) + 2, len(self.outputs))
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()

    @torch.inference_mode()
    def generate(self, words):
        """Free-running greedy decoding. No teacher labels or grammar fill-ins."""
        ids = [self.vocab.get(w, 1) for w in words]
        tokens = []
        confidence = 1.0
        for _ in range(9):
            scores = self.model(torch.tensor([ids]))[0, -1].softmax(0)
            p, index = scores.max(0)
            confidence = min(confidence, float(p))
            token = self.outputs[int(index)]
            if token == "<end>":
                return tokens, confidence
            tokens.append(token)
            ids.append(self.vocab[token])
        raise ValueError("Unfinished relationship program.")

    def translate(self, text, kind):
        words, values = tokenize(clean(text), kind)
        require(any(w in self.vocab for w in words[1:-1]), "Unknown relationship vocabulary.")
        tokens, confidence = self.generate(words)
        require(confidence >= 0.55, "Uncertain relationship. Please rephrase.")
        return decode(kind, tokens, values, words) | dict(tokens=tokens, confidence=confidence)


def load(path=WEIGHTS):
    return Translator(torch.load(path, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    train(args.epochs, args.threads)
