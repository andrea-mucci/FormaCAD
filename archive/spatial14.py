"""Read unordered dimensions for a ruled loft or a bent circular sweep."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import torch
from torch import nn

from . import dialog10, spatial13
from .fixtures import write_json
from .hybrid_native import require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/spatial14.pt"
KINDS = ("loft", "sweep")
FIELDS = (("base", "waist", "top", "lower", "upper"), ("diameter", "height", "bend"))
ROLES = sum(FIELDS, ())
MEASURE = re.compile(rf'(?<![\w.+-])({dialog10.NUMBER})\s*(mm|cm|inches|inch|in|")(?!\w)')
FILL = set(
    "a an the is of at to be make use please with should it measures measuring set for my and has by give me i want need would like".split()
)


LABELS = {
    "base": ["base diameter", "bottom diameter", "lower end diameter", "diameter at base"],
    "waist": ["middle diameter", "waist diameter", "centre diameter", "diameter at waist"],
    "top": ["top diameter", "upper end diameter", "cap diameter", "diameter at top"],
    "lower": ["lower rise", "first rise", "base to waist height", "bottom section height"],
    "upper": ["upper rise", "second rise", "waist to top height", "top section height"],
    "diameter": ["rod diameter", "circle diameter", "section diameter", "profile diameter"],
    "height": ["vertical height", "total rise", "sweep height", "vertical travel"],
    "bend": ["bend along x", "horizontal offset", "x displacement", "lateral bend"],
}


def words(phrase):
    return set(phrase.split()) - FILL - set(KINDS)


SUPPORT = {key: set().union(*(words(label) for label in labels)) for key, labels in LABELS.items()}


class Reader(nn.Module):
    """No slot positions. Pool within clauses, attend across the set, predict a role per clause."""

    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, 32, padding_idx=0)
        self.attend = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True)
        self.kind = nn.Linear(32, 2)
        self.role = nn.Linear(32, len(ROLES))

    def forward(self, x):
        pad = x.eq(0).all(-1)
        h = self.embedding(x).sum(-2) / x.ne(0).sum(-1, keepdim=True).clamp_min(1)
        h = self.attend(h, src_key_padding_mask=pad)
        pooled = h.masked_fill(pad.unsqueeze(-1), 0).sum(1) / (~pad).sum(1, keepdim=True)
        return self.kind(pooled), self.role(h)


def clauses(text):
    require(isinstance(text, str) and 0 < len(text) <= 800, "Give a short list of dimensions.")
    parts = re.split(r"\s*[,;]\s*|\.\s+", dialog10.clean(text))
    require(
        len(parts) in (3, 5),
        "Use one measurement per clause, with units. Separate clauses with commas.",
    )
    rows = []
    for part in parts:
        matches = list(MEASURE.finditer(part))
        require(len(matches) == 1, "Give exactly one explicit length per clause.")
        m = matches[0]
        words = (part[: m.start()] + " " + part[m.end() :]).strip()
        require(
            re.fullmatch(r"[a-z =]+", words), "Use plain dimension labels and positive lengths."
        )
        tokens = [w for w in words.replace("=", " ").split() if w not in FILL]
        require(0 < len(tokens) <= 10, "Name each dimension.")
        rows.append(dict(phrase=part, tokens=tokens, mm=dialog10.length(m[0])))
    return rows


def encode(rows, vocab):
    x = torch.zeros(5, 10, dtype=torch.long)
    for i, row in enumerate(rows):
        for j, w in enumerate(row["tokens"]):
            require(w in vocab, f"Unknown spatial term '{w}'. Rephrase before export.")
            x[i, j] = vocab[w]
    return x


@lru_cache(maxsize=4)
def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Reader(len(state["vocab"]) + 1)
    model.load_state_dict(state["model"])
    return model.eval(), state["vocab"]


def canonical(kind, p):
    def number(k):
        # Preserve the input float on the trip through the bounded compiler.
        from decimal import Decimal

        return format(Decimal(str(p[k])), "f")

    if kind == "loft":
        a, b, c, d, e = map(number, FIELDS[0])
        return f"Loft diameters {a}, {b} and {c} mm with rises {d} and {e} mm"
    a, b, c = map(number, FIELDS[1])
    return f"Sweep a {a} mm diameter circle up {b} mm, bending {c} mm along X"


@torch.inference_mode()
def predict(text, path=WEIGHTS):
    rows = clauses(text)
    model, vocab = load(path)
    kind, role = model(encode(rows, vocab)[None])
    score, index = kind[0].softmax(-1).max(-1)
    op = KINDS[int(index)]
    require(float(score) >= 0.95, "Specify whether you want a loft or sweep.")
    p = {}
    for row, logits in zip(rows, role[0, : len(rows)], strict=True):
        confidence, i = logits.softmax(-1).max(-1)
        key = ROLES[int(i)]
        require(float(confidence) >= 0.90, "Clarify the dimension in " + row["phrase"])
        evidence = set(row["tokens"]) - set(KINDS)
        require(
            evidence and evidence <= SUPPORT[key],
            "Conflicting or incomplete dimension label in " + row["phrase"],
        )
        require(key not in p, "Two measurements appear to describe " + key)
        row.update(field=key, score=float(confidence))
        p[key] = row["mm"]
    require(
        set(p) == set(FIELDS[int(index)]),
        "The proposed operation needs a different set of dimensions.",
    )
    names = {w for r in rows for w in r["tokens"]} & set(KINDS)
    require(not names or names == {op}, "Conflicting operation names.")
    command = canonical(op, p)
    require(spatial13.parse(command) == p, "Conversion changed dimensions.")
    return dict(
        prompt=text,
        operation=op,
        score=float(score),
        assignments=rows,
        parameters=p,
        command=command,
    )


def export(text, root, path=WEIGHTS):
    proposal = predict(text, path)
    report = spatial13.export(proposal["command"], root)
    write_json(root / "interpretation.json", proposal)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument(
        "--approve-export",
        type=Path,
        help="After reviewing the same prompt, build and reimport in a fresh folder.",
    )
    args = p.parse_args()
    try:
        print(json.dumps(predict(args.prompt), indent=2))
        if args.approve_export:
            print(json.dumps(export(args.prompt, args.approve_export), indent=2))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
