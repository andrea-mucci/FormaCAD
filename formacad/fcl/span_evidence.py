"""Align untrusted feature proposals to original Unicode offsets before doing math."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from .ground import segment
from .locators import MODELS, schema
from .spec import FIELDS, require


@dataclass(frozen=True, order=True)
class Quote:
    start: int
    end: int

    def read(self, text):
        return text[self.start : self.end]

    def overlaps(self, other):
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class Claim:
    field: str
    sentence: int
    clause: Quote
    target: Quote
    driver: str
    source: Quote | None


def _find(text, quote, region, *, label=False):
    require(type(quote) is str and 0 < len(quote) <= 768 and quote == quote.strip())
    # Require the entire clause verbatim. ASCII capitalization of a label
    # inside it may differ, but the original coordinates must be unique.
    mode = re.I | re.ASCII if label else 0
    hits = list(
        re.compile("(?=" + re.escape(quote) + ")", mode).finditer(text, region.start, region.end)
    )
    require(len(hits) == 1)
    start = hits[0].start()
    end = start + len(quote)
    # No partial words or numbers, including a decimal truncated at the point.
    require(not (start and text[start - 1].isalnum() and text[start].isalnum()))
    require(not (end < len(text) and text[end - 1].isalnum() and text[end].isalnum()))
    require(not (text[start].isdigit() and start and text[start - 1] == "."))
    require(not (text[end - 1].isdigit() and re.match(r"\.\d", text[end : end + 2])))
    return Quote(start, end)


def _claim(text, spans, keys, row):
    require(type(row) is list and len(row) == 6)
    key, index, phrase, name, driver, source = row
    require(type(index) is int and 1 <= index <= len(spans))
    require(key in keys and (driver == "" or driver in keys) and driver != key)
    require(type(source) is str and bool(driver) == bool(source))
    clause = _find(text, phrase, spans[index - 1])
    target = _find(text, name, clause, label=True)
    ref = _find(text, source, clause, label=True) if driver else None
    require(not ref or not target.overlaps(ref))
    return Claim(key, index, clause, target, driver, ref)


def align(text, output):
    """Keep only unambiguous exact citations. A model gets one vote per field."""
    require(type(output) is str and len(output) <= 16384)
    keys = FIELDS[schema(text)]
    spans = segment(text)
    try:
        rows = json.loads(output)
    except (ValueError, RecursionError):
        return {}
    if type(rows) is not list or len(rows) > 2 * len(keys):
        return {}
    counts = Counter()
    claims = {}
    for row in rows:
        if type(row) is list and row and row[0] in keys:
            counts[row[0]] += 1
        try:
            claim = _claim(text, spans, keys, row)
        except ValueError:
            continue
        claims[claim.field] = claim
    return {k: c for k, c in claims.items() if counts[k] == 1}


def _agree(a, b):
    return (
        a.sentence == b.sentence
        and a.driver == b.driver
        and a.target.overlaps(b.target)
        and (not a.driver or a.source.overlaps(b.source))
    )


def corroborate(text, outputs):
    """Agree on ownership and overlapping mentions independently of any values.

    A broad mention bridging two incompatible spans cannot create a quorum.
    Preserve the original boundaries for each model, without stitching text.
    """
    require(type(outputs) is dict and outputs.keys() == set(MODELS))
    by_model = {name: align(text, outputs[name]) for name in MODELS}
    groups = {}
    for key in FIELDS[schema(text)]:
        votes = {name: claims[key] for name, claims in by_model.items() if key in claims}
        pairs = [(a, b) for a, b in combinations(votes, 2) if _agree(votes[a], votes[b])]
        if len(pairs) in (1, 3):
            groups[key] = {m: votes[m] for pair in pairs for m in pair}
    return groups
