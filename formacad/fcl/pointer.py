"""Quantity pointers. The language model never writes a length, angle or tooth count."""

import re

from .evidence_check import convert, decimal, marks
from .ground import segment
from .review import ERRORS, Inventory, decode
from .spec import require, wire


def index(text):
    lookup = {}
    lines = []
    for span in segment(text):
        s = span.quote
        try:
            nums = marks(s.lower())
        except ERRORS:
            nums = []
        chunks = []
        offset = 0
        for m in nums:
            key = "#" + str(len(lookup) + 1)
            lookup[key] = span, m
            chunks += [s[offset : m.pos], key + ":", s[m.pos : m.end]]
            offset = m.end
        lines.append(f"[{span.index}] " + "".join(chunks) + s[offset:])
    return lookup, "\n".join(lines)


def convert_record(raw, text):
    try:
        table, _ = index(text)
        f, *parts, last = raw.split()
        values = dict(x.split("=") for x in parts if x != "pocket")
        require(wire(f, values) + " " + last == raw)
        for k, s in values.items():
            if "#" not in s:
                require(
                    s in ("?", "choice", "conflict")
                    or re.fullmatch(r"[a-z]+(?:[*/]2)?@[1-9][0-9]?", s)
                )
                continue
            prefix, _, n = s.partition("#")
            span, m = table["#" + n]
            require(not prefix or prefix == "twice" or re.fullmatch("[a-z]+[+-]", prefix))
            v, _ = convert(k, m, span.quote.lower(), "", False)
            if prefix == "twice":
                require(
                    k
                    in (
                        "diameter",
                        "seat",
                        "bore",
                        "shaft",
                        "hub",
                        "foot",
                        "waist",
                        "shoulder",
                        "mouth",
                        "gap",
                    )
                )
                from fractions import Fraction

                v = decimal(Fraction(v) * 2)
                prefix = ""
            values[k] = prefix + v + "@" + str(span.index)
        return decode(wire(f, values) + " " + last)
    except ERRORS:
        return Inventory("invalid")
