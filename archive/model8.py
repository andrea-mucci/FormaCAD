"""Learn operation and argument anchors directly from conversational requests."""

from functools import lru_cache
from pathlib import Path
import re
from typing import NamedTuple

import torch
from torch import nn

from . import whole7 as w
from .hybrid_native import require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/model8.pt"
ASK = "Specify the plate, units, and two or three features in order, with sizes, center positions and any links to earlier features."
TAGS = ["outside", *("op:" + k for k in w.FIELDS), *w.ROLES]
LIMIT = 160
ALIASES = dict(
    slab="plate",
    baseplate="plate",
    blank="plate",
    bore="hole",
    aperture="window",
    opening="window",
    cutout="window",
    rectangle="window",
    recess="pocket",
    pad="boss",
    post="boss",
    stud="boss",
    dia="diameter",
    ø="diameter",
    **{"⌀": "diameter", "×": "by"},
    negative="opposite",
    negated="opposite",
    negate="opposite",
    matching="same",
    matches="same",
    linked="link",
    tied="link",
    tie="link",
    locked="link",
    lock="link",
    share="link",
    shared="link",
    aligned="align",
    centred="center",
    centered="center",
    centre="center",
    centres="centers",
    operation="feature",
    first="ref1",
    second="ref2",
    millimeter="mm",
    millimeters="mm",
    millimetre="mm",
    millimetres="mm",
    centimeter="cm",
    centimeters="cm",
    centimetre="cm",
    centimetres="cm",
    inch="in",
    inches="in",
    tall="high",
    proud="high",
    horizontal="x",
    vertical="y",
)
# Preserve original offsets even for compact dimensions and Unicode operators.
TOKEN = re.compile(r"[+−-]?(?:\d*\.\d+|\d+)|[^\W\d_]+|[^\s]", re.UNICODE)
# Unsupported intent must survive token masking. These examples cover common
# contradictions, profiles, finishing operations and non-unit affine scales.
BLOCK = re.compile(
    r"\b(?:avoid|exclude|delete|extra|additional|rotate|mirror|threads?|grooves?|ribs?|"
    r"slots?|bosses|holes|windows|pockets|no|not|never|without|except|instead|omit|skip|"
    r"remove|ignore|cancel|unspecified|unknown|maybe|either|or|unless|radius|radii|"
    r"fillets?|chamfers?|edges?|corners?|bevels?|rounded|rounding|polish|deburr|"
    r"offsets?|degrees|taper(?:ed)?|threaded|blind|counterbore|countersink|pattern|third|"
    r"square|oval|elliptic(?:al)?|ellipse|hex(?:agon(?:al)?)?|triang(?:le|ular)|polygon(?:al)?|"
    r"independent(?:ly)?|unlinked|unrelated|unlink|detach|twice|half|double|triple|"
    r"times|plus|minus|subtract|multiply|divide|scaled?|ratio|sum|difference)\b"
    r"|\brectangular\s+(?:through\s+)?(?:hole|boss|pocket)\b"
    r"|n['’]t\b|[/±%*°]|[+−-](?![.\d])(?=\s)",
    re.I,
)


class Token(NamedTuple):
    start: int
    end: int
    word: str


def scan(text):
    require(isinstance(text, str) and 0 < len(text) <= 6000, ASK)
    tokens = []
    for m in TOKEN.finditer(text):
        word = m[0].lower()
        if word in ",:;=#":
            continue
        if word[-1].isdigit():
            if tokens and tokens[-1].word == "feature":
                require(word in ("1", "2"), ASK)
                word = "ref" + word
            else:
                word = "<n>"
        elif word == "in" and (not tokens or tokens[-1].word != "<n>"):
            word = "inside"
        else:
            word = ALIASES.get(word, word)
        tokens.append(Token(*m.span(), word))
    require(0 < len(tokens) <= LIMIT, ASK)
    return tokens


def units(tokens, *, default=None):
    """Explicit suffix, shared trailing unit of a triple, or one unambiguous global unit."""
    words = [t.word for t in tokens]
    unsupported = set(
        "m meter meters metre metres ft foot feet yard yards yd mil mils microns micron um µm μm nm dm km thou".split()
    )
    require(not any(t in unsupported for t in words), ASK)
    require(
        not any(a == "<n>" and b in ('"', "'", "″", "′") for a, b in zip(words, words[1:])), ASK
    )
    require(not any(a in w.MM and b in w.MM for a, b in zip(words, words[1:])), ASK)
    suffix = {i: i + 1 for i, t in enumerate(words[:-1]) if t == "<n>" and words[i + 1] in w.MM}
    unit_ids = [i for i, t in enumerate(words) if t in w.MM]
    require(unit_ids, ASK)
    for i, j in list(suffix.items()):
        if (
            i >= 4
            and words[i - 4 : i + 1 : 2] == ["<n>"] * 3
            and all(words[k] in ("x", "by") for k in (i - 3, i - 1))
        ):
            suffix[i - 4] = suffix[i - 2] = j
    for i, t in enumerate(words):
        if t == "<n>" and i not in suffix:
            require(default in unit_ids or len({words[j] for j in unit_ids}) == 1, ASK)
            suffix[i] = default if default is not None else unit_ids[0]
    return suffix


def encode_row(row):
    tokens = scan(row["text"])
    anchors = {(t.start, t.end): i for i, t in enumerate(tokens)}
    labels = [[0, -100] for _ in tokens]
    request = row["request"]
    ops = ["plate", *(f["kind"] for f in request["features"])]

    def tag(span, label, link=None):
        index = anchors.get(tuple(span))
        require(index is not None and labels[index][0] == 0, "Use distinct whole-token anchors.")
        labels[index] = [TAGS.index(label), w.LINKS.index(link) if link else -100]

    for i, op in enumerate(ops):
        tag(row["spans"][f"f{i}" if i else "plate"], "op:" + op)
        for field in w.FIELDS[op]:
            key = w.name(i, field)
            span = row["spans"][key]
            if key in request.get("relations", {}):
                rel = request["relations"][key]
                link = ("same" if rel["scale"] == 1 else "opposite") + rel["source"][1]
                a, b = span["link"]
                anchor = next((t for t in tokens if a <= t.start and t.end <= b), None)
                require(anchor is not None, ASK)
                tag(anchor[:2], field, link)
            else:
                tag(span["value"], field, "copy")
    return [t.word for t in tokens], labels


class Reader(nn.Module):
    def __init__(self, n):
        super().__init__()
        d = 56
        self.embed = nn.Embedding(n, d, padding_idx=0)
        self.local = nn.Sequential(
            nn.Conv1d(d, d, 7, padding=3), nn.GELU(), nn.Conv1d(d, d, 5, padding=2)
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.08, batch_first=True),
            1,
            enable_nested_tensor=False,
        )
        self.tags = nn.Linear(d, len(TAGS))
        self.links = nn.Linear(d, len(w.LINKS))

    def forward(self, x):
        h = self.embed(x)
        h = self.encoder(
            h + self.local(h.transpose(1, 2)).transpose(1, 2), src_key_padding_mask=x.eq(0)
        )
        return self.tags(h), self.links(h)


@lru_cache(maxsize=4)
def load(path=WEIGHTS):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Reader(len(obj["vocab"]) + 2)
    model.load_state_dict(obj["state"])
    return model.eval(), obj["vocab"]


def replay(candidate):
    return w.lower(candidate["trace"])["request"]


def check_links(tokens, labels, ops, args, evidence):
    """Reject explicit reference disagreements and retain the source phrase for review."""
    refs = {i for i, t in enumerate(tokens) if t.word in ("ref1", "ref2")}
    by_start = {t.start: i for i, t in enumerate(tokens)}
    consumed = set()
    mentions = set()
    for arg in args:
        link = arg["link"]
        if link == "copy":
            continue
        key = w.name(arg["owner"], arg["field"])
        span = evidence[key]["link"]
        i = by_start[span[0]]
        # The network cannot introduce a sign inversion without an explicit cue.
        require((tokens[i].word == "opposite") == link.startswith("opposite"), ASK)
        # Inspect the link anchor and following context up to the next predicted field.
        # A repeated source noun is useful only if it identifies one earlier feature.
        previous = ops[: arg["owner"]]
        segment = []
        for j in range(i, min(i + 10, len(tokens))):
            if j > i and (labels[j] != "outside" or tokens[j].word == "."):
                break
            segment.append(j)
        mentions.update(segment)
        explicit = [j for j in segment if j in refs]
        if explicit:
            require(len(explicit) == 1 and tokens[explicit[0]].word[-1] == link[-1], ASK)
            consumed.update(explicit)
            span[1] = tokens[explicit[0]].end
        else:
            for j in reversed(segment):
                op = {"window": "rectangle"}.get(tokens[j].word, tokens[j].word)
                if op in previous:
                    require(previous.count(op) == 1 and previous.index(op) == int(link[-1]), ASK)
                    span[1] = tokens[j].end
                    break
    require(consumed == refs, ASK)
    nouns = {"plate", "hole", "boss", "window", "pocket"}
    for i, t in enumerate(tokens):
        if t.word == "opposite":
            require(labels[i] in w.ROLES, ASK)
        if t.word in nouns:
            expected = "op:" + ("rectangle" if t.word == "window" else t.word)
            require(labels[i] == expected or (labels[i] == "outside" and i in mentions), ASK)


@torch.inference_mode()
def predict(text, path=WEIGHTS):
    tokens = scan(text)
    require(not BLOCK.search(text), ASK)
    unit = units(tokens)
    model, vocab = load(path)
    x = torch.tensor([[vocab.get(t.word, 1) for t in tokens]])
    tag_scores, link_scores = model(x)
    tags, links = [p[0].softmax(-1).max(-1) for p in (tag_scores, link_scores)]
    args = []
    evidence = {}
    scores = []
    # Features and their arguments must occur in contiguous groups. An operation
    # noun may follow its dimensions, e.g. "a 10 mm diameter hole".
    labels = [TAGS[i] for i in tags.indices.tolist()]
    ops = [s[3:] for s in labels if s.startswith("op:")]
    require(3 <= len(ops) <= 4 and ops[0] == "plate", ASK)
    owner = 0
    seen = False
    fields = set()
    for i, (t, label) in enumerate(zip(tokens, labels, strict=True)):
        require((t.word != "<n>" or label in w.ROLES), ASK)
        if label == "outside":
            continue
        require(owner < len(ops), ASK)
        scores.append(float(tags.values[i]))
        anchor = [t.start, t.end]
        if label.startswith("op:"):
            require(not seen and ops[owner] == label[3:], ASK)
            seen = True
            evidence[f"f{owner}" if owner else "plate"] = anchor
        else:
            require(label in w.FIELDS[ops[owner]] and label not in fields, ASK)
            fields.add(label)
            key = w.name(owner, label)
            link = w.LINKS[int(links.indices[i])]
            scores.append(float(links.values[i]))
            if link == "copy":
                require(i in unit, ASK)
                u = tokens[unit[i]]
                value = [text[t.start : t.end].replace("−", "-"), u.word]
                evidence[key] = dict(value=anchor, unit=[u.start, u.end])
            else:
                require(t.word != "<n>", ASK)
                value = None
                evidence[key] = dict(link=anchor)
            args.append(dict(owner=owner, field=label, link=link, value=value))
        if seen and len(fields) == len(w.FIELDS[ops[owner]]):
            owner += 1
            seen = False
            fields.clear()
    require(owner == len(ops) and min(scores) >= 0.55, ASK)
    check_links(tokens, labels, ops, args, evidence)
    candidate = w.lower(
        dict(operations=ops, arguments=args, evidence=evidence, minimum_score=round(min(scores), 6))
    )
    candidate.update(route="model8", source="conversational transformer")
    return candidate
