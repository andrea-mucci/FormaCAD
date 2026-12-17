"""Recompute typed quantities using the smallest unambiguous coordination."""

import re
from dataclasses import replace

from . import obligations
from .decision import FAIL
from .fusion import supported
from .spec import require


def pieces(p):
    s = p.quote
    start = 0
    for m in re.finditer(r"\s*(?:,\s*(?:and\s+)?|\band\b\s+|$)", s, re.I):
        if m.start() > start:
            yield replace(
                p,
                start=p.start + start,
                end=p.start + m.start(),
                quote=s[start : m.start()],
            )
        start = m.end()


def evidence(k, b, p):
    parts = list(pieces(p))
    if len(parts) > 1:
        matches = []
        for q in parts:
            if not obligations.role(k, q.quote.lower()):
                continue
            try:
                e = supported(k, b, q)
                if "offset" in e:
                    e["offset"] += q.start - p.start
                matches.append(dict(e, fragment=q.quote, clause=p.quote))
            except FAIL:
                pass
        require(len(matches) <= 1)
        if matches:
            return matches[0]
    return supported(k, b, p)
