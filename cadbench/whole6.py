"""One encoder, autoregressive CAD operations and grounded measurement roles."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import math
import re

import torch
from torch import nn

from . import features4, finish4
from .hybrid_native import require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/whole6.pt"
OPS = (
    "start",
    "end",
    "plate",
    "rectangle",
    "hole",
    "line_x",
    "line_y",
    "grid",
    *(k + "_" + e for k in ("fillet", "chamfer") for e in ("top", "bottom", "vertical")),
)
ROLES = "width depth thickness x y length span diameter index n pitch nx ny px py size".split()
LIMIT = 64
ASK = (
    "Specify a plate, one centered through feature, optional pattern and optional exterior finish."
)
NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
UNIT = r"mm|cm|in"
TRIPLE = re.compile(rf"(?<![\w.+-])({NUM})\s*[x×]\s*({NUM})\s*[x×]\s*({NUM})\s*({UNIT})\b", re.I)
TOKEN = re.compile(rf"(?P<num>{NUM})(?:\s*(?P<unit>{UNIT})\b)?|[a-z]+|[^\s]", re.I)
# Lexical variants share embeddings. No sentence boundaries or operation labels enter the encoder.
ALIASES = {
    alias: root
    for root, aliases in {
        "plate": "slab",
        "rectangle": "rectangular",
        "hole": "bore",
        "diameter": "dia",
        "window": "opening cutout aperture",
        "repeat": "array tile replicate pattern arrange",
        "feature": "operation",
        "pitch": "step spacing",
        "instances": "positions total",
        "fillet": "round",
        "chamfer": "bevel",
        "vertical": "upright",
        "top": "upper topside",
        "bottom": "lower underside",
        "edges": "rim perimeter corners",
        "center": "centre centered centred",
    }.items()
    for alias in aliases.split()
}
FILL = set(
    "a an the this please start begin use need want with of at for by from to into make add cut sketch drill mill put apply give on in around over off through all way single and then next now finally using as along outside outer exterior external four altogether including original seed base stock part center".split()
)


def tokens(text):
    require(isinstance(text, str) and 0 < len(text) <= 6000, ASK)
    text = TRIPLE.sub(r"width \1 \4 depth \2 \4 thickness \3 \4", text.lower())
    text = re.sub(r"\b(?:for|on) (?:this|the) plate\b", "", text)
    require(
        not re.search(
            r"\b(?:vertical|upright) (?:rim|perimeter)\b|\b(?:top|bottom|upper|lower) corners\b",
            text,
        ),
        ASK,
    )
    require(
        not re.search(
            r"\bfour\b(?!\s+(?:(?:outside|outer|exterior|external|vertical|upright|top|bottom|upper|lower)\s+)*(?:edges|corners)\b)",
            text,
        ),
        ASK,
    )
    text = re.sub(r"\bthe plate (?=(?:top|bottom|upper|lower|upright|vertical)\b)", "", text)
    require(not re.search(r"\bfrom (?:the )?(?:top|bottom|left|right|edge|rim)\b", text), ASK)
    require(
        not re.search(
            r"\b(?:top|bottom|upper|lower)\s+(?:(?:outer|outside|exterior|external)\s+)*corners\b|\b(?:vertical|upright)\s+(?:(?:outer|outside|exterior|external)\s+)*(?:rim|perimeter)\b",
            text,
        ),
        ASK,
    )
    # Do not silently interpret a radius as a chamfer setback, or vice versa.
    require(not (re.search(r"\b(?:bevel|chamfer)\b", text) and re.search(r"\bradius\b", text)), ASK)
    require(not (re.search(r"\b(?:fillet|round)\b", text) and re.search(r"\bsetback\b", text)), ASK)
    words = []
    values = {}
    for m in TOKEN.finditer(text):
        if m["num"]:
            unit = m["unit"]
            if unit == "in" and words and words[-1] == "feature":
                unit = None
            values[len(words)] = (m["num"], unit)
            words.append("<measure>" if unit else "<count>")
        else:
            raw = m[0]
            word = ALIASES.get(raw, raw)
            if word not in FILL and raw not in ",.:;=#":
                words.append(word)
    require(0 < len(words) <= LIMIT and values, ASK)
    return words, values


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        d = 40
        self.embed = nn.Embedding(n, d, padding_idx=0)
        self.local = nn.Conv1d(d, d, 5, padding=2)
        self.encoder = nn.TransformerEncoderLayer(d, 4, 80, 0.05, batch_first=True)
        self.copy = nn.Linear(d, len(ROLES))
        self.op = nn.Embedding(len(OPS), d)
        self.position = nn.Embedding(5, d)
        self.decoder = nn.TransformerDecoderLayer(d, 4, 80, 0.05, batch_first=True)
        self.out = nn.Linear(d, len(OPS))

    def encode(self, x):
        h = self.embed(x)
        h = h + self.local(h.transpose(1, 2)).transpose(1, 2)
        return self.encoder(h, src_key_padding_mask=x.eq(0))

    def decode(self, h, pad, prefix):
        n = prefix.shape[1]
        t = self.op(prefix) + self.position(torch.arange(n, device=h.device))
        mask = torch.ones(n, n, dtype=torch.bool, device=h.device).triu(1)
        return self.out(self.decoder(t, h, tgt_mask=mask, memory_key_padding_mask=pad))


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(len(obj["vocab"]) + 1)
    model.load_state_dict(obj["state"])
    return model.eval(), obj["vocab"]


@torch.inference_mode()
def generate(words, values, path=WEIGHTS):
    model, vocab = load(path)
    require(all(t in vocab for t in words), ASK)
    x = torch.tensor([[vocab[t] for t in words]])
    h = model.encode(x)
    prefix = [OPS.index("start")]
    scores = []
    for _ in range(5):
        logits = model.decode(h, x.eq(0), torch.tensor([prefix]))[0, -1]
        prob, idx = logits.softmax(-1).max(0)
        scores.append(float(prob))
        if OPS[int(idx)] == "end":
            break
        prefix.append(int(idx))
    else:
        raise ValueError("Unterminated CAD program.")
    ops = [OPS[i] for i in prefix[1:]]
    probs, indices = model.copy(h)[0, list(values)].softmax(-1).max(-1)
    scores.extend(probs.tolist())
    roles = [ROLES[i] for i in indices.tolist()]
    require(len(set(roles)) == len(values), "Conflicting measurement roles.")
    return dict(
        operations=ops,
        copies={k: list(v) for k, v in zip(roles, values.values(), strict=True)},
        minimum_score=round(min(scores), 6),
    )


def schema(ops):
    require(2 <= len(ops) <= 4 and ops[0] == "plate" and ops[1] in ("hole", "rectangle"), ASK)
    tail = ops[2:]
    pattern = tail.pop(0) if tail and tail[0] in ("line_x", "line_y", "grid") else None
    finish = tail.pop(0) if tail and tail[0] in OPS[8:] else None
    require(not tail, ASK)
    return pattern, finish


def evidence(words, values, trace):
    """Veto inconsistent decodes. Never change a predicted opcode or reassign a number."""
    ops = trace["operations"]
    pattern, finish = schema(ops)
    remaining = set(range(len(words)))

    def consume(i, allowed):
        require(i in remaining and words[i] in allowed, ASK)
        remaining.remove(i)

    def one(*allowed):
        hits = [i for i in remaining if words[i] in allowed]
        require(len(hits) == 1, ASK)
        consume(hits[0], allowed)
        return hits[0]

    plate = one("plate")
    seed = one(ops[1])
    require(plate < seed, ASK)
    if ops[1] == "rectangle" and "window" in words:
        one("window")
    if pattern:
        require(one("repeat", "row") > seed, ASK)
    # Axis tokens paired with coordinates are consumed before resolving a line direction.
    if finish:
        kind, edge = finish.split("_")
        require(min(one(kind), one(edge), one("edges")) > seed, ASK)
        for name in ("radius", "size", "setback"):
            if name in words:
                one(name)
    for i, k in zip(values, trace["copies"], strict=True):
        consume(i, ["<measure>", "<count>"])
        if k in ("width", "depth", "thickness"):
            require(plate < i < seed, ASK)
            consume(i - 1, [k])
        elif k in ("x", "y", "length", "span", "diameter"):
            require(i > seed, ASK)
            consume(i - 1, ["width" if k == "span" else k])
        elif k == "index":
            consume(i - 1, ["feature"])
        elif k in ("n", "nx", "ny"):
            consume(i + 1, [dict(n="instances", nx="columns", ny="rows")[k]])
        elif k in ("pitch", "px", "py"):
            consume(i - 1, ["pitch"])
            if k != "pitch":
                consume(i - 2, [k[-1]])
        else:
            require(k == "size" and i > seed, ASK)
    if pattern and pattern != "grid":
        require(one(pattern[-1]) > seed, ASK)
    require(not remaining, ASK)


def lower(trace):
    """Type-check a generated program and compile live dimensions and pattern links."""
    ops = trace["operations"]
    pattern, finish = schema(ops)
    vals = {}
    for k, (s, u) in trace["copies"].items():
        if k in ("index", "n", "nx", "ny"):
            require(u is None and s.isdigit() and len(s) <= 2, ASK)
            vals[k] = int(s)
        else:
            require(u in ("mm", "cm", "in"), ASK)
            v = float(Decimal(s) * Decimal({"mm": "1", "cm": "10", "in": "25.4"}[u]))
            require(math.isfinite(v) and abs(v) <= 10000, ASK)
            vals[k] = v
    names = {k: k for k in ("width", "depth", "thickness")}
    names.update(x="f1_x", y="f1_y")
    fixed = set()
    if ops[1] == "rectangle":
        names.update(length="f1_length", span="f1_width")
    else:
        names.update(diameter="f1_diameter")
    if pattern:
        fixed.add("index")
        if pattern == "grid":
            fixed.update(["nx", "ny"])
            names.update(px="pitch_x", py="pitch_y")
        else:
            fixed.add("n")
            names.update(pitch="pitch_" + pattern[-1])
    if finish:
        names.update(size="finish_size")
    require(set(vals) == set(names) | fixed, ASK)
    params = {names[k]: vals[k] for k in ("width", "depth", "thickness")}
    a = dict(
        route="whole6",
        trace=trace,
        request=dict(parameters=params, features=[], edits=[]),
        bindings=[],
        questions=[],
        warnings=[],
        source="whole-design transformer",
        reading=None,
    )
    spec = {}
    if ops[1] == "rectangle":
        spec["rectangle"] = dict(
            x=vals["x"], y=vals["y"], length=vals["length"], width=vals["span"]
        )
    else:
        dims = {k: names[k] for k in ("x", "y", "diameter")}
        params.update({name: vals[k] for k, name in dims.items()})
        a["request"]["features"].append(
            dict(kind="hole", mirror="none", x_from="center", y_from="center", **dims)
        )
    if pattern:
        counts = dict(x=1, y=1)
        if pattern == "grid":
            counts.update(x=vals["nx"], y=vals["ny"])
            pitch = dict(x=vals["px"], y=vals["py"])
        else:
            axis = pattern[-1]
            counts[axis] = vals["n"]
            pitch = {axis: vals["pitch"]}
        require(
            vals["index"] == 1
            and all(counts[k] >= 2 and v != 0 for k, v in pitch.items())
            and math.prod(counts.values()) <= 16,
            ASK,
        )
        spec["pattern"] = dict(index=1, counts=counts, pitch=pitch)
    a = features4.apply(a, spec)
    if finish:
        kind, edge = finish.split("_")
        a = finish4.apply(
            a,
            dict(
                kind=kind, edges=edge, size=vals["size"], source=" ".join(trace["copies"]["size"])
            ),
        )
    a["bindings"] = [
        dict(parameter=names[k], field=names[k], source=" ".join(pair))
        for k, pair in trace["copies"].items()
        if k in names
    ]
    return a


def replay(a):
    return lower(a["trace"])["request"]


def predict(text, path=WEIGHTS):
    words, values = tokens(text)
    trace = generate(words, values, path)
    require(trace["minimum_score"] >= 0.70, "Uncertain whole-design prediction.")
    evidence(words, values, trace)
    return lower(trace)
