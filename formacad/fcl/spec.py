"""Small closed, unit-typed CAD graph. All arithmetic is exact."""

import hashlib
import re
from dataclasses import dataclass
from fractions import Fraction

FIELDS = {
    "transmission": "module driver driven face shaft key gap backlash".split(),
    "gears": "module driver driven face bore shaft backlash".split(),
    "vase": "foot waist shoulder mouth height lower upper floor flutes amplitude twist".split(),
    "plate": "length width thickness diameter depth".split(),
    "spindle": "shaft seat hub face key gap".split(),
    "ornament": "foot mouth swell height wall floor ribs bands relief twist".split(),
}
UNITS = {k: "mm" for keys in FIELDS.values() for k in keys}
UNITS.update(
    ribs="count",
    bands="count",
    driver="count",
    driven="count",
    flutes="count",
    twist="deg",
)
NUM = r"[0-9]{1,6}(?:\.[0-9]{1,6})?"
TERM = re.compile(r"([a-z]+)(?:([-+*/])(" + NUM + "))?")


def require(cond):
    if not cond:
        raise ValueError("outside supported contract")


def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def literal(s):
    require(re.fullmatch(NUM, s) and Fraction(s) > 0)
    a, _, b = s.partition(".")
    return (str(int(a)) + "." + b.rstrip("0")).rstrip(".")


def expr(k, s):
    require(k in UNITS)
    if re.fullmatch(NUM, s):
        n = literal(s)
        require(UNITS[k] != "count" or "." not in n)
        return n
    t = TERM.fullmatch(s)
    require(t and UNITS[k] == UNITS.get(t[1]) == "mm")
    if not t[2]:
        return s
    n = literal(t[3])
    require(t[2] in "+-" or n == "2")
    return t[1] + t[2] + n


def wire(f, pairs, refs=None):
    require(f in FIELDS and set(pairs) == set(FIELDS[f]))
    parts = [f]
    for k in FIELDS[f]:
        if k == "diameter":
            parts.append("pocket")
        parts.append(k + "=" + pairs[k] + (f"@{refs[k]}" if refs is not None else ""))
    return " ".join(parts)


@dataclass(frozen=True)
class Design:
    family: str
    items: tuple

    def __post_init__(self):
        require(self.family in FIELDS and [k for k, _ in self.items] == FIELDS[self.family])
        for k, v in self.items:
            require(expr(k, v) == v)
        self.resolve()

    @property
    def line(self):
        return wire(self.family, dict(self.items))

    @property
    def rev(self):
        return digest("FCL/0.10\0" + self.line)

    def impact(self, keys):
        found = set(keys)
        for _ in self.items:
            for k, v in self.items:
                t = TERM.fullmatch(v)
                if t and t[1] in found:
                    found.add(k)
        return found

    def resolve(self):
        raw = dict(self.items)
        seen = set()
        val = {}

        def go(k):
            if k in val:
                return val[k]
            require(k in raw and k not in seen)
            seen.add(k)
            t = TERM.fullmatch(raw[k])
            if not t:
                n = Fraction(raw[k])
            else:
                n = go(t[1])
                if t[2]:
                    q = Fraction(t[3])
                    n = {"+": n + q, "-": n - q, "*": n * q, "/": n / q}[t[2]]
            require(0 < n < 1000000)
            val[k] = n
            return n

        return {k: go(k) for k in raw}

    @classmethod
    def parse(cls, line, cited=False):
        require(type(line) is str and 0 < len(line) <= 512 and line.isascii())
        f, *tail = line.split(" ")
        require(f in FIELDS)
        items = []
        refs = {}
        spelling = {}
        for w in tail:
            if w == "pocket":
                continue
            k, v = w.split("=")
            if cited:
                v, r = v.split("@")
                require(re.fullmatch("[1-9][0-9]?", r))
                refs[k] = int(r)
            spelling[k] = v
            items.append((k, expr(k, v)))
        d = cls(f, tuple(items))
        require(wire(f, spelling, refs if cited else None) == line)
        return (d, refs) if cited else d


def envelope(d):
    v = d.resolve()
    if d.family == "transmission":
        require(2 * v["shaft"] <= 10 * v["key"] <= 3 * v["shaft"])
        for n, (a, b) in zip(
            v.values(),
            [
                (1.75, 2.5),
                (18, 36),
                (18, 36),
                (10, 18),
                (12, 16),
                (3, 4.5),
                ("0.06", "0.20"),
                ("0.18", "0.34"),
            ],
            strict=True,
        ):
            require(Fraction(a) <= n <= Fraction(b))
        return
    if d.family == "plate":
        require(
            v["diameter"] < v["width"] < v["length"] <= 500 and v["depth"] < v["thickness"] <= 100
        )
        require(min(v.values()) >= Fraction(1, 10))
        return
    if d.family == "spindle":
        bounds = [(20, 40), (14, 36), (36, 80), (24, 64), (5, 10), ("0.06", "0.20")]
        require(3 <= v["shaft"] - v["seat"] <= 8 and v["hub"] - v["shaft"] >= 16)
        require(2 * v["shaft"] <= 10 * v["key"] <= 3 * v["shaft"])
    elif d.family == "ornament":
        bounds = [
            (50, 90),
            (45, 85),
            (8, 24),
            (110, 170),
            (3, 6),
            (4, 12),
            (5, 10),
            (2, 4),
            (2, 7),
            (15, 60),
        ]
    elif d.family == "gears":
        bounds = [
            (1, 3),
            (18, 48),
            (18, 48),
            (4, 18),
            (5, 16),
            (3, 15),
            ("0.15", "0.35"),
        ]
        require(v["bore"] - v["shaft"] >= Fraction(1, 5))
        require((min(v["driver"], v["driven"]) - Fraction(5, 2)) * v["module"] - v["bore"] >= 4)
        require(v["backlash"] <= Fraction(22, 100) * v["module"])
    else:
        bounds = [
            (55, 90),
            (45, 75),
            (75, 110),
            (50, 85),
            (110, 170),
            (2, 6),
            (2, 6),
            (4, 12),
            (5, 12),
            (1, 3),
            (30, 150),
        ]
        require(all(v["waist"] < v[k] < v["shoulder"] for k in ("foot", "mouth")))
    for n, (a, b) in zip(v.values(), bounds, strict=True):
        require(Fraction(a) <= n <= Fraction(b))
