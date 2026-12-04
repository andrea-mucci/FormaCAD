"""Decode four to six named features with longer attention and explicit reference checks."""

import re
import torch

from . import model9 as m, model10 as prev, model11_data as data
from .hybrid_native import require

WEIGHTS = m.WEIGHTS.with_name("model11.pt")
SMALL = WEIGHTS.with_name("model11_small.pt")
load = m.load
scan = data.scan
ASK = "Describe four to six separate features on a plate. Give sizes, center coordinates and explicit earlier sources for linked fields."
BLOCK = re.compile(m.BLOCK.pattern.replace("|fourth|", "|seventh|"), re.I)


def eligible(text):
    if not isinstance(text, str) or not 0 < len(text) <= 6000 or BLOCK.search(text):
        return False
    try:
        words = [t.word for t in scan(text)]
    except ValueError:
        return False
    return "plate" in words and sum(t in m.NOUN[1:] for t in words) >= 4


def replay(candidate):
    return m.w.lower(candidate["trace"], max_features=data.MAX)["request"]


def _pin(logits, i, k):
    logits[0, i].fill_(-1e4)
    logits[0, i, k] = 0


def constrain(tokens, heads, *, max_features=data.MAX):
    """Bind explicitly named fields and references while retaining neural operation anchors."""
    words = [t.word for t in tokens]
    tag, owner, sign, source = [x.clone() for x in heads]
    for i, word in enumerate(words):
        label = prev._label(words, i)
        # After the plate, a labelled X can follow another value directly.
        # "Y -7, X -51, diameter 10" has no punctuation tokens. Prefer the
        # explicit X over treating it as a product separator in this case.
        if word == "<n>" and any(t in m.NOUN[1:] for t in words[:i]):
            j = i - 1
            while j >= 0 and words[j] in ("is", "of", "to", "at", "fixed"):
                j -= 1
            if (
                j >= 0
                and words[j] == "x"
                and (i + 1 == len(words) or words[i + 1] not in ("wide", "long"))
            ):
                if j < 1 or words[j - 1] != "<n>" or label == "diameter":
                    label = "x"
        if label:
            if label == "depth" and any(w in m.NOUN[1:] for w in words[:i]):
                label = "recess"
            _pin(tag, i, m.TAGS.index(label))
    tags = [m.TAGS[t] for t in tag[0].argmax(-1)]
    anchors = [i for i, t in enumerate(tags) if t.startswith("op:")]
    ops = [tags[i][3:] for i in anchors]
    require(5 <= len(ops) <= max_features + 1 and ops[0] == "plate", ASK)
    for i, op in zip(anchors, ops, strict=True):
        require(words[i] == m.NOUN[m.OPS.index(op)], ASK)
    points = [i for i, t in enumerate(tags) if t != "outside"]
    start = 0
    for stop, w in enumerate([*words, "."]):
        if w not in (".", "?", "!", ";"):
            continue
        local = [k for k, i in enumerate(anchors) if start <= i < stop]
        fields = [i for i in points if start <= i < stop and tags[i] in m.w.ROLES]
        for j, i in enumerate(fields):
            if len(local) == 1:
                _pin(owner, i, local[0])
            elif not local and len(fields) == 1:
                # The owner may follow the verb in "link feature 4 Y to feature 2".
                split = next(
                    (k for k in range(i + 1, stop) if words[k] in ("to", "as", "with")), None
                )
                end = split if words[i] in ("link", "match", "keep", "align") and split else i
                target = m._resolve(words[start:end], ops)
                if target is not None:
                    _pin(owner, i, target)
            if words[i] == "<n>":
                continue
            end = fields[j + 1] if j + 1 < len(fields) else stop
            end = next((a for a in anchors if i < a < end), end)
            begin = i + 1
            if words[i] in ("link", "match", "keep", "align"):
                begin = next(
                    (k + 1 for k in range(begin, end) if words[k] in ("to", "as", "with")), begin
                )
            src = m._resolve(words[begin:end], ops)
            require(src is not None and src > 0, ASK)
            _pin(source, i, src)
        start = stop + 1
    return tag, owner, sign, source


@torch.inference_mode()
def predict(text, path=WEIGHTS, *, constrained=True):
    require(eligible(text), ASK)
    return decode(text, path, scan, data.MAX, constrained) | dict(
        route="model11", source="Long-design transformer"
    )


def decode(text, path, scanner, max_features, constrained):
    ts = scanner(text)
    for j, t in enumerate(ts[1:-1], 1):
        if (
            t.word == "in"
            and text[t.start : t.end].lower() == "in"
            and ts[j - 1].word == "<n>"
            and ts[j - 1].end < t.start
            and ts[j + 1].word in prev.MEASURES
            and text[t.end : ts[j + 1].start].isspace()
        ):
            raise ValueError("Spell out inches or specify a metric unit before the field name.")
    unit_map = prev.units(ts)
    # The pointer head selects one anchor slot per possible operation.
    require(len(ts) >= max_features + 1, ASK)
    net, vocab = load(path)
    require(
        net.order.num_embeddings == max_features + 1, "Use a checkpoint for this feature count."
    )
    x = torch.tensor([[vocab.get(t.word, 1) for t in ts]])
    heads = net(x)
    scores = constrain(ts, heads, max_features=max_features) if constrained else heads
    labels, trace = m._assign(ts, scores, max_features=max_features)
    size = sum(m.TAGS[label[0]].startswith("op:") for label in labels)
    require(5 <= size <= max_features + 1, ASK)
    for i, (role, owner, sign, src) in enumerate(labels):
        if owner < 0:
            continue
        require(float(scores[1][0, i, owner]) > -1e4, ASK)
        key = m.w.name(owner, m.TAGS[role])
        trace[key].update(
            owners=[round(float(v), 5) for v in heads[1][0, i].softmax(-1)[:size]],
            sources=[round(float(v), 5) for v in heads[3][0, i].softmax(-1)[:size]]
            if sign
            else None,
            raw_role=m.TAGS[int(heads[0][0, i].argmax())],
            role_score=round(float(heads[0][0, i].softmax(-1)[role]), 5),
        )
    result = m._compile(text, ts, labels, unit_map=unit_map, max_features=max_features)
    result["trace"].update(
        pointers=trace, constrained=constrained, parameters=sum(p.numel() for p in net.parameters())
    )
    return result
