"""Read fields in varying order, retaining source positions for every decision."""

import re
import torch

from . import model9 as m, model10, model11, model13
from .hybrid_native import require
from .language12 import check_intent

WEIGHTS = model13.WEIGHTS.with_name("model14.pt")
ASK = model13.ASK
eligible = model13.eligible
replay = model13.replay
POSTFIX = dict(
    wide="width",
    depth_suffix="depth",
    thick="thickness",
    across="diameter",
    long="length",
    high="height",
)


# Words with no structural role share a learned embedding. The inherited
# random unknown-token replacement also masks operation nouns in training,
# so its unknown embedding alone is unreliable at the start of a clause.
STRUCTURE = (
    set(m.NOUN)
    | set(m.REFS)
    | set(m.w.ROLES)
    | set(m.w.MM)
    | model10.REFERENCES
    | {
        "<n>",
        "feature",
        "by",
        "center",
        "(",
        ")",
        ".",
        "!",
        "?",
        "'",
        "’",
        "s",
        "as",
        "to",
        "with",
        "dimension",
        "dimensions",
        "measurements",
        "units",
        "sizes",
        "default",
        "inside",
        "are",
        "is",
    }
)


def scan(text):
    """Represent a trailing label distinctly from the next leading label.

    Gen-13 drops prepositions. Inspect the original gap so '20 for X' cannot
    turn into an X prefix for the following number. Offsets remain verbatim.
    """
    tokens = model13.scan(text)
    result = []
    for i, t in enumerate(tokens):
        word = t.word
        j = i - 1
        if j >= 0 and tokens[j].word in m.w.MM:
            j -= 1
        if j >= 0 and tokens[j].word == "<n>":
            suffix = POSTFIX.get(word)
            if word in m.w.ROLES and re.fullmatch(
                r"\s+for\s+(?:the\s+)?", text[tokens[i - 1].end : t.start], re.I
            ):
                suffix = word
            if suffix:
                t = t._replace(word="after_" + suffix)
        if t.word not in STRUCTURE and not t.word.startswith("after_"):
            t = t._replace(word="<word>")
        result.append(t)
    require(model13.bindings(tokens) == model13.bindings(result), ASK)
    return result


def load(path=WEIGHTS):
    net, vocab = m.load(path)
    require("after_depth" in vocab, "Use a Gen-14 reader checkpoint.")
    return net, vocab


def validate_labels(row):
    text = row["text"]
    require(eligible(text), ASK)
    check_intent(text)
    ts = scan(text)
    _, labels = m.encode_row(row, scanner=scan)
    result = m._compile(text, ts, labels, unit_map=model10.units(ts), max_features=8)
    require(result["request"] == row["request"], "Annotation disagrees with graph.")
    return result["trace"]["evidence"]


def check(tokens, trace):
    model13.check_bindings(tokens, trace)
    by_start = {
        span["value"][0]: k
        for k, span in trace["evidence"].items()
        if isinstance(span, dict) and "value" in span
    }
    for i, t in enumerate(tokens):
        if not t.word.startswith("after_"):
            continue
        j = i - 1
        if j >= 0 and tokens[j].word in m.w.MM:
            j -= 1
        require(j >= 0 and tokens[j].start in by_start, ASK)
        key = by_start[tokens[j].start]
        field = t.word.removeprefix("after_")
        if "_" in key and field == "depth":
            field = "recess"
        require(key.split("_")[-1] == field, ASK)


@torch.inference_mode()
def predict(text, path=WEIGHTS, *, constrained=True):
    require(eligible(text), ASK)
    check_intent(text)
    require(
        not re.search(
            r"\b(?:counterbore|countersink|chamfer|fillet|slot|groove|taper|thread|less|more|smaller|larger|unless|other than|rather than|excluding|unconnected|independent of|stagger|angled|tilted|teardrop|oblong|rounded|underside|off centre|off center)\b",
            text,
            re.I,
        ),
        ASK,
    )
    load(path)
    result = model11.decode(text, path, scan, 8, constrained)
    check(scan(text), result["trace"])
    return result | dict(
        route="model14", source="Permutation-trained eight-feature pointer transformer"
    )
