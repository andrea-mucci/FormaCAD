"""Read four to eight plate features and retain every field's original text span."""

import re

import torch

from . import model9 as m, model11 as old, model12_data as data
from .hybrid_native import require

WEIGHTS = m.WEIGHTS.with_name("model12.pt")
SMALL = WEIGHTS.with_name("model12_small.pt")
scan = data.scan
ASK = "Describe four to eight plate features, their dimensions and explicit links to earlier features."
BLOCK = re.compile(old.BLOCK.pattern.replace("|seventh|", "|ninth|"), re.I)


def load(path=WEIGHTS):
    return m.load(path)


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


def validate_labels(row):
    text = row["text"]
    require(eligible(text), ASK)
    _, labels = m.encode_row(row, scanner=scan)
    result = m._compile(
        text, scan(text), labels, unit_map=old.prev.units(scan(text)), max_features=data.MAX
    )
    require(result["request"] == row["request"], "Annotation disagrees with the graph")
    return result["trace"]["evidence"]


@torch.inference_mode()
def predict(text, path=WEIGHTS, *, constrained=True):
    from .language12 import check_intent

    require(eligible(text), ASK)
    check_intent(text)
    try:
        result = old.decode(text, path, scan, data.MAX, constrained)
    except ValueError as e:
        if str(e) in (m.ASK, old.ASK, m.w.ASK):
            raise ValueError(ASK) from e
        raise
    return result | dict(route="model12", source="Eight-feature pointer transformer")
