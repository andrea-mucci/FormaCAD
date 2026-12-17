"""Reader independent of model, benchmark labels and CAD. Offsets count Unicode characters."""

import re
from dataclasses import dataclass

from .spec import TERM, require, wire


@dataclass(frozen=True)
class Span:
    index: int
    turn: int
    start: int
    end: int
    quote: str


def segment(text, turn=1, start=1):
    require(type(text) is str and 0 < len(text) <= 4096)
    spots = []
    a = 0
    for m in re.finditer(r"[;\n]+|\.(?=\s|$)|\Z", text):
        piece = text[a : m.start()]
        if piece.strip():
            i = a + len(piece) - len(piece.lstrip())
            j = a + len(piece.rstrip())
            spots.append(Span(len(spots) + start, turn, i, j, text[i:j]))
        a = m.end()
    require(0 < len(spots) <= 40)
    return spots


@dataclass(frozen=True)
class Reading:
    family: str
    spans: tuple
    facts: tuple
    missing: str = ""
    options: tuple = ()

    def factmap(self):
        return {k: v for k, v, _ in self.facts}

    def sources(self):
        return {k: i for k, _, i in self.facts}

    def output(self, cited=False):
        if self.missing:
            return "ask " + self.missing
        return wire(self.family, self.factmap(), self.sources() if cited else None)

    def proof(self):
        byid = {p.index: p for p in self.spans}

        def trace(k):
            t = TERM.fullmatch(self.factmap()[k])
            return [self.sources()[k]] + (trace(t[1]) if t else [])

        require(not self.missing)
        return [
            dict(field=k, binding=v, chain=[vars(byid[i]) for i in trace(k)])
            for k, v, _ in self.facts
        ]
