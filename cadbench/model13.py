"""Compact prose reader with source-preserving lexical normalization."""

import re

import torch

from . import model9 as m, model10, model11, model12 as old
from .hybrid_native import require
from .language12 import check_intent

WEIGHTS = old.WEIGHTS.with_name("model13.pt")
ASK = old.ASK
eligible = old.eligible
replay = old.replay

# Keep content words, unknown words, units, reference delimiters and punctuation.
# Never reconstruct character offsets from a rewritten prompt.
GLUE = frozenset(
    """
a an the my this i we it its should must will be have has please need needs
want wants would like could you give use put place add build make include
specify set measuring measure measures is stay stays fixed comes come
of at and next then also moving on for start all
""".split()
)


def bindings(tokens):
    return {tokens[i].start: tokens[j].start for i, j in model10.units(tokens).items()}


def scan(text):
    raw = old.scan(text)
    words = [t.word for t in raw]
    result = []
    stock = True
    skip = 0
    for i, t in enumerate(raw):
        if i < skip:
            continue
        word = t.word
        if word in m.NOUN[1:]:
            stock = False
        if word in GLUE:
            continue
        if stock and words[i : i + 3] == ["front", "to", "back"]:
            word = "deep"
            skip = i + 3
        elif stock and word == "across":
            word = "wide"
        elif word == "tall":
            word = "high"
        # Distinguish a postfix depth from a prefix naming the next value.
        if word == "deep":
            word = "depth_suffix"
        result.append(type(t)(t.start, t.end, word))
    # Delimiters also introduce sources in deferred instructions such as
    # "link feature 4 Y to feature 1". Preserve that boundary for replay.
    compact = []
    words = [t.word for t in result]
    verb = False
    for i, t in enumerate(result):
        word = t.word
        if (
            word == "keep"
            and i + 2 < len(words)
            and words[i + 1] in m.w.ROLES
            and words[i + 2] in model10.REFERENCES
        ):
            continue
        if word in ("to", "as", "with"):
            if not verb:
                continue
            verb = False
        elif word in ("link", "match", "align", "keep"):
            if compact and compact[-1].word in m.w.ROLES:
                t = type(t)(t.start, t.end, "same")
                verb = False
            else:
                verb = True
        elif word in (".", "!", "?", "<n>"):
            verb = False
        compact.append(t)
    result = compact
    require(bindings(raw) == bindings(result), "Clarify which units apply to each dimension.")
    return result


def load(path=WEIGHTS):
    net, vocab = m.load(path)
    require("depth_suffix" in vocab, "Use a Gen-13 reader checkpoint.")
    return net, vocab


def validate_labels(row):
    text = row["text"]
    require(eligible(text), ASK)
    check_intent(text)
    ts = scan(text)
    _, labels = m.encode_row(row, scanner=scan)
    result = m._compile(text, ts, labels, unit_map=model10.units(ts), max_features=8)
    require(result["request"] == row["request"], "Annotation disagrees with the graph")
    return result["trace"]["evidence"]


def check_bindings(tokens, trace):
    """Refuse a feasible assignment that contradicts an explicit dimension label."""
    words = [t.word for t in tokens]
    index = {t.start: i for i, t in enumerate(tokens)}
    anchors = set()
    for arg in trace["arguments"]:
        owner = arg["owner"]
        role = arg["field"]
        span = trace["evidence"][m.w.name(owner, role)]
        i = index[span["value" if "value" in span else "link"][0]]
        anchors.add(i)
        before = words[i - 1] if i else None
        if before in m.w.ROLES:
            # X separates stock dimensions in a product. Feature X labels a coordinate.
            if before != "x" or owner:
                require(before == ("depth" if role == "recess" else role), ASK)
        if words[i] != "<n>":
            require(words[i] in model10.REFERENCES, ASK)
            continue
        j = i + 1
        if j < len(words) and words[j] in m.w.MM:
            j += 1
        suffix = words[j] if j < len(words) else None
        expected = model10.SIZE.get(suffix)
        if suffix == "depth_suffix":
            expected = "recess" if owner else "depth"
        if expected:
            require(expected == role, ASK)
    for i, w in enumerate(words):
        if w in model10.REFERENCES:
            require(i in anchors, ASK)


@torch.inference_mode()
def predict(text, path=WEIGHTS, *, constrained=True):
    require(eligible(text), ASK)
    check_intent(text)
    require(
        not re.search(
            r"\b(?:less|more|smaller|larger|unless|other than|rather than|excluding|unconnected|independent of|stagger|angled|tilted|teardrop|oblong|rounded|underside|off centre|off center)\b",
            text,
            re.I,
        ),
        ASK,
    )
    load(path)
    try:
        result = model11.decode(text, path, scan, 8, constrained)
    except ValueError as e:
        if str(e) in (m.ASK, model11.ASK, m.w.ASK):
            raise ValueError(ASK) from e
        raise
    check_bindings(scan(text), result["trace"])
    return result | dict(route="model13", source="Normalized eight-feature pointer transformer")
