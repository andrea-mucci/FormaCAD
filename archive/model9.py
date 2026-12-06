"""Predict field owners and reference targets by attention over operation anchors."""

from functools import lru_cache
from pathlib import Path
import re

import torch
from torch import nn

from . import model8 as old, whole7 as w
from .hybrid_native import require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/model9.pt"
ASK = "Specify each feature's sizes and center coordinates. For a linked field, identify its owner, source and sign."
TAGS = old.TAGS
SIGNS = ("copy", "same", "opposite")
OPS = list(w.FIELDS)
NOUN = ("plate", "hole", "window", "pocket", "boss")
units = old.units
BLOCK = re.compile(
    # Third can identify the owner. An independent numeric literal is allowed.
    old.BLOCK.pattern.replace("|third|", "|fourth|").replace("independent(?:ly)?|", "")
    + r"|\bindependent(?:ly)?\s+(?:of|from)\b|\b(?:disregard|unsure|undecided|tbd|roughly|approximately|cancelled|reversed|omit|scaled|separate from)\b",
    re.I,
)
ALIASES = dict(
    third="ref3",
    follows="link",
    follow="link",
    track="link",
    tracks="link",
    coupled="link",
    equal="same",
    equals="same",
    inherit="link",
    inherits="link",
    aligned="align",
    mirrors="opposite",
    dpt="depth",
    h="height",
    cutout="window",
    coincident="same",
    flipped="opposite",
    inverted="opposite",
    peg="boss",
    cylinder="boss",
)


def scan(text, *, max_features=3, limit=old.LIMIT):
    require(isinstance(text, str) and 0 < len(text) <= 6000, ASK)
    ts = []
    for m in old.TOKEN.finditer(text):
        word = m[0].lower()
        if word in ",:;=#":
            continue
        if word[-1].isdigit():
            if ts and ts[-1].word == "feature":
                require(word in {str(i) for i in range(1, max_features + 1)}, ASK)
                word = "ref" + word
            else:
                word = "<n>"
        elif word == "in" and (not ts or ts[-1].word != "<n>"):
            word = "inside"
        else:
            ordinals = ("fourth", "fifth", "sixth", "seventh", "eighth")
            if max_features > 3 and word in ordinals[: max_features - 3]:
                word = "ref" + str(4 + ordinals.index(word))
            word = ALIASES.get(word, old.ALIASES.get(word, word))
        ts.append(old.Token(*m.span(), word))
    require(0 < len(ts) <= limit, ASK)
    return ts


def encode_row(row, *, scanner=scan):
    ts = scanner(row["text"])
    index = {(t.start, t.end): i for i, t in enumerate(ts)}
    labels = [[0, -100, -100, -100] for _ in ts]
    req = row["request"]

    def mark(span, tag, owner=-100, sign=-100, source=-100):
        i = index.get(tuple(span))
        require(i is not None and not labels[i][0], "Use distinct whole-token anchors.")
        labels[i] = [TAGS.index(tag), owner, sign, source]

    for i, op in enumerate(["plate", *(f["kind"] for f in req["features"])]):
        mark(row["spans"][f"f{i}" if i else "plate"], "op:" + op)
        for field in w.FIELDS[op]:
            key = w.name(i, field)
            span = row["spans"][key]
            if key in req.get("relations", {}):
                rel = req["relations"][key]
                a, b = span["link"]
                t = next((t for t in ts if t.start == a and t.end <= b), None)
                require(t is not None, ASK)
                mark(t[:2], field, i, 1 if rel["scale"] == 1 else 2, int(rel["source"][1]))
            else:
                mark(span["value"], field, i, 0)
    return [t.word for t in ts], labels


def anchors(tags, count=4):
    # Plate and a bounded number of operations. Missing anchors are masked from both pointers.
    op = (tags >= 1) & (tags <= len(OPS))
    pos = torch.arange(tags.size(1), device=tags.device)
    idx = torch.where(op, pos, tags.size(1)).topk(count, largest=False).values
    valid = idx.lt(tags.size(1))
    idx = idx.clamp_max(tags.size(1) - 1)
    return idx, valid, (tags.gather(1, idx) - 1).clamp(0, len(OPS) - 1)


class Reader(nn.Module):
    def __init__(self, vocab, *, width=64, layers=1, max_features=3):
        super().__init__()
        d = width
        self.embed = nn.Embedding(len(vocab) + 2, d, padding_idx=0)
        self.local = nn.Sequential(
            nn.Conv1d(d, d, 7, padding=3), nn.GELU(), nn.Conv1d(d, d, 5, padding=2)
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, 0.07, batch_first=True),
            layers,
            enable_nested_tensor=False,
        )
        self.tag = nn.Linear(d, len(TAGS))
        self.sign = nn.Linear(d, 3)
        self.order = nn.Embedding(max_features + 1, d)
        self.kind = nn.Embedding(len(OPS), d)
        self.query = nn.Linear(d, 64)
        self.key = nn.Linear(d, 64)
        self.bias = nn.Sequential(nn.Linear(10, 24), nn.GELU(), nn.Linear(24, 2))
        for name, words in [
            ("noun", NOUN),
            ("ordinal", ["", *(f"ref{i}" for i in range(1, max_features + 1))]),
        ]:
            self.register_buffer(name, torch.tensor([vocab.get(t, -1) for t in words]))

    def forward(self, x, tags=None):
        h = self.embed(x)
        h = self.encoder(
            h + self.local(h.transpose(1, 2)).transpose(1, 2), src_key_padding_mask=x.eq(0)
        )
        logits = self.tag(h)
        count = self.order.num_embeddings
        idx, valid, kind = anchors(logits.argmax(-1) if tags is None else tags, count)
        order = torch.arange(count, device=x.device)
        k = (
            h.gather(1, idx[:, :, None].expand(-1, -1, h.size(2)))
            + self.order(order)
            + self.kind(kind)
        )
        q = self.query(h).view(*x.shape, 2, 32)
        k = self.key(k).view(x.size(0), count, 2, 32)
        scores = torch.einsum("btjd,bajd->btaj", q, k) / 32**0.5
        # Signed distance to each operation plus proximity of preceding and
        # following mentions of its name or ordinal. Repeated nouns match both.
        pos = torch.arange(x.size(1), device=x.device)[None, :, None]
        delta = pos - idx[:, None, :]
        cues = [delta.sign(), delta.abs().float().log1p(), delta.lt(0), delta.gt(0)]
        for mention in (
            x[:, :, None].eq(self.noun[kind][:, None, :]),
            x[:, :, None].eq(self.ordinal),
        ):
            before = pos - torch.where(mention, pos, -999).cummax(1).values
            after = torch.where(mention, pos, 999).flip(1).cummin(1).values.flip(1) - pos
            cues.extend([torch.exp(-before / 4), torch.exp(-after / 4), mention])
        scores = (scores + self.bias(torch.stack(cues, -1).float())).masked_fill(
            ~valid[:, None, :, None], -1e4
        )
        return logits, scores[..., 0], self.sign(h), scores[..., 1]


@lru_cache(maxsize=4)
def load(path=WEIGHTS):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    net = Reader(obj["vocab"], **obj.get("architecture", {}))
    net.load_state_dict(obj["state"])
    return net.eval(), obj["vocab"]


def replay(candidate):
    return w.lower(candidate["trace"])["request"]


REFS = tuple(f"ref{i}" for i in range(1, 9))


def _resolve(words, ops):
    """Resolve explicit ordinals and unique noun mentions. Repeated names need an ordinal."""
    refs = {int(t[-1]) for t in words if t in REFS}
    names = {OPS[NOUN.index(t)] for t in words if t in NOUN}
    require(len(refs) <= 1 and len(names) <= 1, ASK)
    if refs:
        j = next(iter(refs))
        require(j < len(ops) and (not names or ops[j] in names), ASK)
        return j
    if names:
        op = next(iter(names))
        require(ops.count(op) == 1, ASK)
        return ops.index(op)
    return None


def _compile(text, ts, labels, *, unit_map=None, max_features=3):
    """Check explicit evidence against both predictions before compiling a graph."""
    words = [t.word for t in ts]
    unit = units(ts) if unit_map is None else unit_map
    tags = [TAGS[r[0]] for r in labels]
    anchors = [i for i, t in enumerate(tags) if t.startswith("op:")]
    ops = [tags[i][3:] for i in anchors]
    require(3 <= len(ops) <= max_features + 1 and ops[0] == "plate" and "plate" not in ops[1:], ASK)
    evidence = {"plate" if not j else f"f{j}": list(ts[i][:2]) for j, i in enumerate(anchors)}
    mentions = set(anchors)
    args = []
    last = -1
    points = [i for i, t in enumerate(tags) if t != "outside"]
    for p, i in enumerate(points):
        tag = tags[i]
        if i in anchors:
            require(words[i] not in NOUN or OPS[NOUN.index(words[i])] == tag[3:], ASK)
            last = i
            continue
        _, owner, sign, src = labels[i]
        require(0 <= owner < len(ops) and tag in w.FIELDS[ops[owner]], ASK)
        key = w.name(owner, tag)
        t = ts[i]
        stop = points[p + 1] if p + 1 < len(points) else len(ts)
        bound = next((j for j in range(i + 1, stop) if words[j] in (".", "?", "!")), stop)
        start = last + 1
        for j in range(start, i):
            if words[j] in (".", "?", "!"):
                start = j + 1
        before = list(range(start, i))
        if sign == 0:
            require(i in unit, ASK)
            u = ts[unit[i]]
            value = [text[t.start : t.end].replace("−", "-"), u.word]
            evidence[key] = dict(value=list(t[:2]), unit=list(u[:2]))
            link = "copy"
            last = i
        else:
            require(sign in (1, 2) and 0 < src < owner and words[i] != "<n>", ASK)
            require((words[i] == "opposite") == (sign == 2), ASK)
            segment = list(range(i, bound))
            # A leading verb can introduce the target and source in one phrase,
            # such as "link the window Y to feature 1". Split before the source.
            split = next((j for j in segment if words[j] in ("to", "as", "with")), None)
            if split is not None and words[i] in ("link", "keep", "match", "align"):
                before.extend(range(i, split))
                segment = list(range(split, bound))
            names = [j for j in segment if words[j] in NOUN or words[j] in REFS]
            if names:
                last = names[-1]
                require(_resolve(words[names[0] : last + 1], ops[:owner]) == src, ASK)
                # A terminal field after the source noun explicitly names the
                # source dimension. Do not turn "hole X" into "hole Y". A
                # following measurement can instead begin the next field.
                end = last + 1
                if words[end : end + 2] in (["'", "s"], ["’", "s"]):
                    end += 2
                if (
                    end < len(words)
                    and words[end] in w.ROLES
                    and (end + 1 == len(words) or words[end + 1] in (".", "?", "!"))
                ):
                    require(words[end] == ("depth" if tag == "recess" else tag), ASK)
                mentions.update(names)
            else:
                require(
                    words[i] in ("align", "same", "opposite", "link", "match", "keep")
                    and sum(tag in w.FIELDS[op] for op in ops[1:owner]) == 1,
                    ASK,
                )
                last = i
            evidence[key] = dict(link=[t.start, ts[last].end])
            link = SIGNS[sign] + str(src)
            value = None
        explicit = [j for j in before if words[j] in NOUN or words[j] in REFS]
        if explicit:
            require(_resolve([words[j] for j in explicit], ops) == owner, ASK)
            mentions.update(explicit)
        args.append(dict(owner=owner, field=tag, link=link, value=value))
    for i, word in enumerate(words):
        if word in NOUN or word in REFS:
            require(i in mentions, ASK)
        if word in ("<n>", "opposite"):
            require(tags[i] in w.ROLES, ASK)
    return w.lower(
        dict(operations=ops, arguments=args, evidence=evidence, interpreted_text=text),
        max_features=max_features,
    )


def validate_labels(row):
    text = row["text"]
    require(not BLOCK.search(text), ASK)
    result = _compile(text, scan(text), encode_row(row)[1])
    require(result["request"] == row["request"], ASK)
    return result["trace"]["evidence"]


def _best_two(scores, slots):
    """Keep the two strongest partial bijections for each occupied set.

    Future scores depend only on the remaining slots. This preserves both
    the optimum and the ambiguity margin without enumerating n! orders.
    """
    states = {0: [(0.0, ())]}
    for row in scores.tolist():
        following = {}
        for mask, prefix in states.items():
            for k in slots:
                if mask & (1 << k):
                    continue
                options = following.setdefault(mask | (1 << k), [])
                options.extend((score + row[k], order + (k,)) for score, order in prefix)
                options.sort(reverse=True)
                del options[2:]
        states = following
    return next(iter(states.values()))


def _assign(ts, heads, *, max_features=3):
    """Find the most likely bijection between predicted field mentions and eligible operations."""

    tag, owner, sign, source = [v[0].softmax(-1) for v in heads]
    labels = [[i, -100, -100, -100] for i in tag.argmax(-1).tolist()]
    ops = [TAGS[t][3:] for t, *_ in labels if TAGS[t].startswith("op:")]
    require(3 <= len(ops) <= max_features + 1 and ops[0] == "plate", ASK)
    trace = {}
    for field in w.ROLES:
        positions = [i for i, (t, *_) in enumerate(labels) if TAGS[t] == field]
        slots = [i for i, op in enumerate(ops) if field in w.FIELDS[op]]
        require(len(positions) == len(slots), ASK)
        if not slots:
            continue
        scores = owner[positions].clamp_min(1e-9).log()
        ranking = _best_two(scores, slots)
        require(len(ranking) == 1 or ranking[0][0] - ranking[1][0] > 0.45, ASK)
        for i, k in zip(positions, ranking[0][1], strict=True):
            s = int(sign[i].argmax())
            require((ts[i].word == "<n>") == (s == 0), ASK)
            require(float(tag[i, labels[i][0]]) > 0.40 and float(sign[i, s]) > 0.5, ASK)
            src = -100
            if s:
                valid = [j for j in range(1, k) if field in w.FIELDS[ops[j]]]
                require(valid, ASK)
                src = max(valid, key=lambda j: float(source[i, j]))
                require(float(source[i, src]) > 0.35, ASK)
            labels[i][1:] = [k, s, src]
            trace[w.name(k, field)] = dict(
                owner=k,
                source=None if not s else src,
                owners=[round(float(v), 5) for v in owner[i, : len(ops)]],
                sources=[round(float(v), 5) for v in source[i, : len(ops)]] if s else None,
                role_score=round(float(tag[i, labels[i][0]]), 5),
                sign_score=round(float(sign[i, s]), 5),
            )
    return labels, trace


@torch.inference_mode()
def predict(text, path=WEIGHTS):
    ts = scan(text)
    require(len(ts) >= 4 and not BLOCK.search(text), ASK)
    units(ts)
    net, vocab = load(path)
    x = torch.tensor([[vocab.get(t.word, 1) for t in ts]])
    labels, trace = _assign(ts, net(x))
    candidate = _compile(text, ts, labels)
    candidate["trace"]["pointers"] = trace
    return candidate | dict(route="model9", source="cross-feature pointer transformer")
