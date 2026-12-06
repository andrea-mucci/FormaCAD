"""Isolate context by replacing learned convolution scores with single-token odds."""

from collections import Counter
import json
import math

from . import segment3 as s
from .hybrid_native import require


class Unigram:
    def __init__(self, rows):
        starts = Counter()
        other = Counter()
        for row in rows:
            gold = set(row["starts"])
            for token, pos in s.tokens(row["text"]):
                (starts if pos in gold else other)[token] += 1
        self.odds = {
            t: math.log((starts[t] + 1) / (other[t] + 1)) for t in starts.keys() | other.keys()
        }
        self.default = math.log(starts.total() / other.total())

    def predict(self, text):
        ts = list(s.tokens(text))
        return s.boundaries(ts, [self.odds.get(t, self.default) for t, _ in ts])


def compare():
    report = json.loads((s.OUT / "segment.json").read_text())
    sets = {k: list(s.dataset(k)) for k in ("train", "test")}
    for k, v in sets.items():
        require(s.digest(v) == report["data"][k]["sha256"], "Changed segmentation inputs.")
    result = s.assess(Unigram(sets["train"]), sets["test"])
    result.pop("errors")
    return dict(data={k: report["data"][k] for k in sets}, unigram=result)


if __name__ == "__main__":
    report = compare()
    print(report["unigram"])
    (s.OUT / "segment-control.json").write_text(json.dumps(report, indent=2) + "\n")
