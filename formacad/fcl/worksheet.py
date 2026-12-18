"""Private, read-only design worksheet. No path from a suggestion to CAD.

A full sentence can fail verification while still containing a useful dimension.
Treat an explicit measurement location as a single resource. Attribute it only
if every maximum matching of compatible fields to locations agrees. This is a
review aid. The compatibility tests can be wrong or incomplete.
"""

import json
import re
import sys
from collections import defaultdict

from . import assembly, clauses, fusion
from .components import inventory
from .decision import FAIL
from .evidence_check import SIZES, marks, span_around
from .ground import segment
from .mentions import conventions
from .obligations import STRONG, ownership
from .phrases import protect
from .relations import parse_edge
from .review import decode
from .spec import FIELDS, TERM, expr, require
from .witness import has


def _matching(edges, forbidden=None):
    """Augment paths on at most eleven fields, with an optional edge removed."""
    matched = {}

    def add(field, seen):
        for source in edges[field]:
            if (field, source) == forbidden or source in seen:
                continue
            seen.add(source)
            if source not in matched or add(matched[source], seen):
                matched[source] = field
                return True
        return False

    for field in edges:
        add(field, set())
    return {f: s for s, f in matched.items()}


def forced(edges):
    match = _matching(edges)
    return {f: s for f, s in match.items() if len(_matching(edges, (f, s))) < len(match)}


def _local(family, p):
    """Generate typed edges within a fragment without using proposal values."""
    text = p.quote.lower()
    if has(
        r"or|half|twice|same|plus|minus|more|less|than|remaining|ratio|equals?|double|subtract|times|follow|track",
        text,
    ):
        return
    for m in marks(text):
        if not m.unit or not m.raw[0].isdigit():
            continue
        near = span_around(text, m)
        for k in FIELDS[family]:
            if k == "gap" or not has(STRONG[k], near):
                continue
            if k in SIZES and not has(r"diameters?|radii|radius|od|dia|ø|⌀", near):
                continue
            try:
                conventions(family, p, [k])
                value, _ = fusion.numeric(k, m, text, near)
                binding = expr(k, value)
                ownership(family, k, binding, p)
                yield k, p.start + m.pos, binding
            except FAIL:
                continue


def _edges(family, p):
    protect(family, p)
    require(not re.search(r"(?<!\w)(?:MM|Mm|mM|Cm|cM|CM)\b|[±≈+*/=<>~]|[-−]\s*\d", p.quote))
    if family in assembly.PER:
        try:
            facts, _ = assembly.sentence(family, p)
        except FAIL:
            facts = []
        if facts:
            for a in facts:
                if a.basis:
                    yield a.field, p.start + (a.offset or 0), a.value
            return
    if edge := parse_edge(family, p.quote):
        if edge[0] != "gap":
            yield edge[0], p.start, edge[1]
        return
    for fragment in clauses.pieces(p):
        yield from _local(family, fragment)


def _indirect(quote):
    """A number in an unresolved comparison may be an offset or residual.

    Withhold literals *after* matching. Removing an edge before matching
    could turn a previously ambiguous measurement into a suggestion.
    """
    s = " ".join(quote.lower().split())
    s = re.sub(r"\b(?:viewed |seen )?from (?:above|below)\b", " ", s)
    return bool(
        has(
            r"respectively|in (?:that |the same )?order|left|remains?|residual|uncut|"
            + fusion.PLUS
            + "|"
            + fusion.MINUS,
            s,
        )
    )


def worksheet(text, drafts=None):
    """No draft can supply a missing value or decide among ambiguous readings."""
    spans = segment(text)
    drafts = {} if drafts is None else drafts
    require(type(drafts) is dict and drafts.keys() <= set(fusion.MODELS))
    views = [decode(v) for v in drafts.values()]
    index = inventory(text)
    family = index["family"]
    edges = defaultdict(dict)
    for p in spans:
        try:
            candidates = list(_edges(family, p))
        except FAIL:
            continue
        for field, pos, value in candidates:
            edges[field][pos] = (value, p.index)
    chosen = forced(edges)
    rows = []
    for field, attributes in index["fields"].items():
        row = dict(field=field, **attributes, state="unresolved")
        if field in edges:
            row.update(state="ambiguous", sources=sorted({i for _, i in edges[field].values()}))
        if field in chosen:
            pos = chosen[field]
            value, i = edges[field][pos]
            if not TERM.fullmatch(value) and _indirect(spans[i - 1].quote):
                row.update(state="review relationship")
                rows.append(row)
                continue
            support = sum(v.family == family and (field, value, i) in v.facts for v in views)
            row.update(
                state="suggestion", suggestion=value, sentence=i, absolute=pos, support=support
            )
        rows.append(row)
    return dict(
        status="review only",
        family=family,
        approved=False,
        operations=index["operations"],
        fields=rows,
        sentences=[vars(p) for p in spans],
    )


if __name__ == "__main__":
    for raw in sys.stdin:
        try:
            require(len(raw) <= 16384)
            result = worksheet(json.loads(raw))
        except FAIL:
            result = dict(status="unrecognized source", approved=False)
        print(json.dumps(result, allow_nan=False), flush=True)
