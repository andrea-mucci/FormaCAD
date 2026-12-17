"""One session per editor. Custody of the source and model identities belongs to the host."""

import re
from dataclasses import dataclass

from .feasible import possible
from .ground import Reading
from .spec import FIELDS, TERM, UNITS, Design, envelope, expr, require, wire

ERRORS = (ValueError, TypeError, KeyError, RecursionError, ArithmeticError)

BLOCK = ("contradictory", "multiple", "unsupported")


@dataclass(frozen=True)
class Inventory:
    state: str
    family: str = ""
    field: str = ""
    facts: tuple = ()

    @property
    def line(self):
        if self.state == "complete":
            return wire(self.family, {k: v for k, v, _ in self.facts})
        if self.field:
            return "ask " + self.field
        return "hold" if self.state in BLOCK else "invalid"


def decode(raw):
    try:
        require(type(raw) is str and raw.isascii() and len(raw) <= 560)
        f, *parts, last = raw.split(" ")
        require(f in FIELDS and last in ("end", "unsupported"))
        pairs = dict(p.split("=") for p in parts if p != "pocket")
        require(wire(f, pairs) + " " + last == raw)
        missing = []
        facts = []
        for k, r in pairs.items():
            if r in ("?", "choice", "conflict"):
                missing.append((k, r))
            else:
                value, index = r.split("@")
                require(re.fullmatch("[1-9][0-9]?", index))
                facts.append((k, expr(k, value), int(index)))
        if last == "unsupported":
            return Inventory("unsupported", f)
        if any(v == "conflict" for _, v in missing):
            return Inventory("contradictory", f)
        if len(missing) > 1:
            return Inventory("multiple", f)
        if missing:
            k, v = missing[0]
            return Inventory("missing" if v == "?" else "ambiguous", f, k, tuple(facts))
        return Inventory("complete", f, "", tuple(facts))
    except ERRORS:
        return Inventory("invalid")


def review_state(s):
    if s in BLOCK or s == "complete":
        return s
    word, _, k = s.partition(" ")
    return s if word in ("ambiguous", "missing") and k in UNITS else "invalid"


def partial(r):
    # Reject cycles and references outside this family before solving inequalities.
    known = r.factmap()
    for k in known:
        seen = set()
        while k != r.missing:
            require(k in known and k not in seen)
            seen.add(k)
            t = TERM.fullmatch(known[k])
            if not t:
                break
            k = t[1]
    possible(r)
    for n in r.options:
        q = known | {
            r.missing: expr(r.missing, str(float(n)) if n.denominator != 1 else str(int(n)))
        }
        envelope(Design.parse(wire(r.family, q)))


def ask(r):
    k = r.missing
    label = {
        "face": "hub axial width" if r.family == "spindle" else "gear face width",
        "driven": "output tooth count",
        "driver": "input tooth count",
        "floor": "floor thickness",
        "lower": "lower radial wall thickness",
        "upper": "upper radial wall thickness",
        "shaft": "shaft diameter",
        "gap": "common total clearance",
        "key": "square key size",
        "bore": "gear bore diameter",
        "seat": "journal diameter",
        "flutes": "flute count",
        "diameter": "pocket diameter",
        "depth": "pocket depth",
        "ribs": "rib count",
        "bands": "axial cycle count",
        "twist": "counterclockwise twist as seen from above",
        "hub": "hub outside diameter",
        "swell": "radial bulge",
        "wall": "radial wall thickness",
        **{x: x + " outside diameter" for x in ("foot", "waist", "mouth", "shoulder")},
    }.get(k, k)
    units = {"count": "", "mm": " in mm", "deg": " in degrees"}[UNITS[k]]
    opts = " or ".join(format(float(n), ".10g") for n in r.options)
    return "What " + label + units + " should I use" + (", " + opts if opts else "") + "?"


def hold(reason):
    return dict(status="hold", reason=reason, approved=False)


@dataclass(frozen=True)
class Pending:
    key: str
    revision: str
    text: str
    plan: Reading


class Desk:
    def __init__(self):
        self.pending = None

    def start(self, text, inventories, reviews, revision="new"):
        self.pending = None
        return self._check(text, inventories, reviews, revision)

    def answer(self, key, reply, inventories, reviews, revision="new"):
        p, self.pending = self.pending, None
        if (
            not p
            or type(key) is not str
            or key != p.key
            or p.revision != revision
            or type(reply) is not str
        ):
            return hold("session")
        return self._check(p.text, inventories, reviews, revision, p.plan, reply)

    def _check(self, *args):
        raise NotImplementedError
