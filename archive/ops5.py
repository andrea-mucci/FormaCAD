"""Trainable operation, edge and numeric role decoder for editable plate extensions."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import math
import re

import torch
from torch import nn

from . import features4, finish4, gen
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/ops5.pt"
OPS = ("rectangle", "line_x", "line_y", "grid", "fillet", "chamfer")
EDGES = ("none", "vertical", "top", "bottom")
ROLES = ("x", "y", "length", "width", "index", "nx", "ny", "px", "py", "size")
LIMIT = 64
UNITS = {"mm": 1, "cm": 10, "in": 25.4}
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
TOKEN = re.compile(rf"(?P<num>{NUMBER})(?:\s*(?P<unit>mm|cm|in)\b)?|[a-z]+|[^\s]", re.I)
CUE = re.compile(
    r"\b(?:rectangular\s+(?:(?:through|sketch)\s+)?(?:opening|cutout|window|cut|aperture)|(?:repeat|array|pattern|tile|replicate)\s+(?:the\s+)?(?:feature|operation))",
    re.I,
)
ASK = "Specify one rectangular through cut, a pattern with total counts and signed pitch, or one outside edge finish per sentence."


def tokens(text):
    # Preserve original decimal strings. Mask values in the neural input.
    text = re.sub(r"\bcent(?:er|re)\s+(?=[xy]\b)", "", text, flags=re.I)
    words = []
    values = {}
    for m in TOKEN.finditer(text.lower()):
        if m["num"]:
            if m["unit"] == "in" and words and words[-1] in ("operation", "feature"):
                values[len(words)] = (m["num"], None)
                words.extend(["<int>", "in"])
                continue
            values[len(words)] = (m["num"], m["unit"])
            words.append("<mm>" if m["unit"] else "<int>")
        elif m[0] not in ",:=#":
            words.append(m[0])
    return words, values


class Decoder(nn.Module):
    """A contextual encoder with parallel operation and copy decisions."""

    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 48, padding_idx=0)
        self.local = nn.Conv1d(48, 48, 5, padding=2)
        self.attention = nn.TransformerEncoderLayer(48, 4, 96, 0.05, batch_first=True)
        self.head = nn.Linear(48, len(OPS) + len(EDGES))
        self.role = nn.Linear(48, len(ROLES))

    def forward(self, x):
        h = self.embed(x)
        h = h + self.local(h.transpose(1, 2)).transpose(1, 2)
        h = self.attention(h, src_key_padding_mask=x.eq(0))
        # The first token is a learned sentence query.
        op, edge = self.head(h[:, 0]).split([len(OPS), len(EDGES)], dim=-1)
        return op, edge, self.role(h[:, 1:])


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Decoder(len(obj["vocab"]))
    model.load_state_dict(obj["state"])
    return model.eval(), obj["vocab"]


def lower(op, edge, fields, text):
    """Type and range checks shared by generated programs and synthetic references."""
    vals = {}
    for k, (s, unit) in fields.items():
        if k in ("index", "nx", "ny"):
            require(not unit and s.isdigit() and len(s) <= 2 and 1 <= int(s) <= 16, ASK)
            vals[k] = int(s)
        else:
            require(unit in UNITS, ASK)
            v = float(Decimal(s) * Decimal(str(UNITS[unit])))
            require(math.isfinite(v) and abs(v) <= 10000, ASK)
            vals[k] = v
    if op == "rectangle":
        keys = ["x", "y", "length", "width"]
        require(
            edge == "none" and set(vals) == set(keys) and min(vals["length"], vals["width"]) > 0,
            ASK,
        )
        return op, {k: vals[k] for k in keys}
    if op in ("fillet", "chamfer"):
        require(edge != "none" and set(vals) == {"size"} and 0.01 < vals["size"] <= 1000, ASK)
        return "finish", dict(
            kind=op, edges=edge, size=vals["size"], text=text, source=" ".join(fields["size"])
        )
    axes = "xy" if op == "grid" else op[-1]
    require(edge == "none" and set(vals) == {"index", *(p + a for a in axes for p in "np")}, ASK)
    counts = {a: vals.get("n" + a, 1) for a in "xy"}
    pitch = {a: vals["p" + a] for a in axes}
    require(
        all(counts[a] >= 2 and pitch[a] != 0 for a in axes) and math.prod(counts.values()) <= 16,
        ASK,
    )
    return "pattern", dict(index=vals["index"], counts=counts, pitch=pitch)


@torch.inference_mode()
def decode(text, path=WEIGHTS):
    words, values = tokens(text)
    model, vocab = load(path)
    require(0 < len(words) < LIMIT and values and all(w in vocab for w in words), ASK)
    x = torch.tensor([[vocab["<query>"], *(vocab[w] for w in words)]])
    op, edge, roles = model(x)
    choices = [op[0], edge[0], *(roles[0, i] for i in values)]
    probs = [float(c.softmax(-1).max()) for c in choices]
    require(min(probs) >= 0.80, "Uncertain operation or dimension. " + ASK)
    oi, ei, *ri = [int(c.argmax()) for c in choices]
    names = [ROLES[i] for i in ri]
    require(len(set(names)) == len(names), ASK)
    fields = dict(zip(names, values.values(), strict=True))
    kind, spec = lower(OPS[oi], EDGES[ei], fields, text)
    check(words, values, names, kind, spec)
    return (
        kind,
        spec,
        dict(
            source="neural",
            text=text,
            operation=OPS[oi],
            edges=EDGES[ei],
            copies={k: " ".join(filter(None, v)) for k, v in fields.items()},
            minimum_score=round(min(probs), 5),
        ),
    )


def check(words, values, names, kind, spec):
    """Veto explicit contradictions and missing anchors. Never repair predictions."""
    w = set(words)
    common = set(
        "please finally next on this plate for the stock then part now a and at with to of use using apply give around by <mm> <int>".split()
    )
    domain = {
        "rectangle": "make cut add sketch rectangular through opening cutout aperture window centered x y length width",
        "pattern": "repeat replicate array pattern tile feature operation x y along in as instances positions total columns rows pitch spacing step",
        "finish": "round fillet chamfer bevel all four outside outer exterior edges rim perimeter corners vertical upright top upper bottom lower size radius setback",
    }
    require(w <= common | set(domain[kind].split()), ASK)
    actions = w & {"fillet", "round", "chamfer", "bevel"}
    if kind == "finish":
        edges = {
            "vertical": "vertical",
            "upright": "vertical",
            "top": "top",
            "upper": "top",
            "bottom": "bottom",
            "lower": "bottom",
        }
        require(
            sum(words.count(a) for a in actions) == 1
            and {edges[k] for k in w & edges.keys()} == {spec["edges"]},
            ASK,
        )
        require(bool(actions & {"fillet", "round"}) == (spec["kind"] == "fillet"), ASK)
        require(not ("setback" in w if spec["kind"] == "fillet" else "radius" in w), ASK)
        require(bool(w & {"rim", "perimeter", "edges", "corners"}), ASK)
        require(not (w & {"rim", "perimeter"} and spec["edges"] == "vertical"), ASK)
        require(not ("corners" in w and spec["edges"] != "vertical"), ASK)
        return
    require(not actions, ASK)
    if kind == "rectangle":
        require(
            words.count("rectangular") == 1
            and all(words.count(k) == 1 for k in ("x", "y", "length", "width")),
            ASK,
        )
        for i, k in zip(values, names, strict=True):
            require(i > 0 and words[i - 1] == k, ASK)
        return
    require(
        sum(words.count(k) for k in ("repeat", "replicate", "tile", "array", "pattern")) == 1, ASK
    )
    require(w & {"operation", "feature"} and set(spec["pitch"]) == w & {"x", "y"}, ASK)
    for i, k in zip(values, names, strict=True):
        if k == "index":
            require(i > 0 and words[i - 1] in ("feature", "operation"), ASK)
        elif k.startswith("n"):
            labels = {"nx": "columns", "ny": "rows"}
            require(
                i + 1 < len(words)
                and words[i + 1]
                in (
                    [labels[k]] if len(spec["pitch"]) == 2 else ["instances", "positions", "total"]
                ),
                ASK,
            )
        else:
            require(i > 0 and words[i - 1] in ("pitch", "spacing", "step"), ASK)
            if len(spec["pitch"]) == 2:
                require(i > 1 and words[i - 2] == k[-1], ASK)


def legacy(text):
    if finish4.CUE.search(text):
        return "finish", finish4.parse(text)
    _, spec = features4.split("Plate. " + text + ".")
    require(len(spec) == 1, ASK)
    return next(iter(spec.items()))


def split(text, path=WEIGHTS):
    """Decode final extension sentences. Retain the narrower Gen-4 grammar on abstention."""
    parts = [s.strip() for s in gen.SENTENCE.split(text.strip().removesuffix("."))]

    def cue(s):
        return (
            CUE.search(s)
            or finish4.CUE.search(s)
            or (
                re.search(r"\bround\b", s, re.I)
                and re.search(r"\b(?:rim|perimeter|corners|edges)\b", s, re.I)
            )
        )

    indices = [i for i, s in enumerate(parts) if cue(s)]
    if not indices:
        return text, {}, None, []
    first = indices[0]
    require(first and indices == list(range(first, len(parts))) and len(indices) <= 3, ASK)
    spec = {}
    trace = []
    order = ["rectangle", "pattern", "finish"]
    last = -1
    for s in parts[first:]:
        try:
            kind, payload, record = decode(s, path)
        except ValueError as exc:
            try:
                kind, payload = legacy(s)
            except ValueError:
                raise exc from None
            record = dict(source="gen4", text=s, operation=kind, reason=str(exc))
        require(order.index(kind) > last, ASK)
        last = order.index(kind)
        spec[kind] = payload
        trace.append(record)
    finish = spec.pop("finish", None)
    return ". ".join(parts[:first]) + ".", spec, finish, trace
