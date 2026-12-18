"""Recognize directed, dimensionally typed formulae without executing user code.

Parse a single named source. Reduce only identities that hold for every value
of that source, and only to the existing FCL wire operations.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

from . import bindings, dimensions, equations, relations
from .evidence_check import LENGTH_UNITS, decimal
from .parametric import Equation
from .spec import NUM, require


@dataclass(frozen=True)
class _Term:
    # A length is slope * source + constant mm. A scalar has slope zero.
    length: bool
    slope: Fraction
    constant: Fraction

    def combine(self, op, rhs):
        if op in ("+", "-"):
            require(self.length == rhs.length)
            sign = 1 if op == "+" else -1
            return _Term(
                self.length, self.slope + sign * rhs.slope, self.constant + sign * rhs.constant
            )
        if rhs.length:
            require(op == "*" and not self.length)
            return rhs.combine(op, self)
        require(op == "*" or (op == "/" and rhs.constant != 0))
        factor = rhs.constant if op == "*" else 1 / rhs.constant
        return _Term(self.length, self.slope * factor, self.constant * factor)

    def edge(self, target, source):
        require(self.length)
        if self.constant:
            require(self.slope == 1)
            op = "add" if self.constant > 0 else "subtract"
            return Equation(target, source, op, decimal(abs(self.constant)))
        choices = {Fraction(1, 2): "half", 1: "copy", 2: "double"}
        require(self.slope in choices)
        return Equation(target, source, choices[self.slope])


class _Formula:
    """Bounded recursive descent. No implicit multiplication or unit defaults."""

    def __init__(self, formula):
        tokens = formula.split()
        require(0 < len(tokens) <= 40 and tokens.count("@") == 1)
        self.stack = tokens[::-1]

    def _take(self, *options):
        if self.stack and self.stack[-1] in options:
            return self.stack.pop()

    def _atom(self):
        if self._take("("):
            item = self._sum()
            require(self._take(")"))
            return item
        if self._take("@"):
            return _Term(True, Fraction(1), Fraction())
        require(self.stack)
        token = self.stack.pop()
        require(re.fullmatch(NUM, token))
        number = Fraction(token)
        unit = self._take(*LENGTH_UNITS)
        if unit:
            return _Term(True, Fraction(), number * LENGTH_UNITS[unit])
        return _Term(False, Fraction(), number / 100 if self._take("%") else number)

    def _product(self):
        item = self._atom()
        while op := self._take("*", "/"):
            item = item.combine(op, self._atom())
        return item

    def _sum(self):
        item = self._product()
        while op := self._take("+", "-"):
            item = item.combine(op, self._product())
        return item

    def parse(self):
        item = self._sum()
        require(not self.stack)
        return item


def _normalize(family, quote):
    # Put punctuation on token boundaries before reducing measurement labels.
    s = re.sub(r"(?<=\d)(?=mm\b|cm\b)", " ", quote)
    s = relations._plain(s.replace("½", " 0.5 "))
    s = bindings._owned(family, s)
    s = re.sub(
        r",? (?:retaining the constraint|with that link retained|keeping the dependency|linked for future size changes|as a linked taper)$",
        "",
        s,
    )
    s = re.sub(
        r"^(.+) (?:as i (?:change|resize) (?:the )?(\w+)|so it updates with (\w+) changes)$",
        lambda m: m[1] if (m[2] or m[3]) in m[1].split() else m[0],
        s,
    )
    s = re.sub(
        r"^for (.+?) (?:take|use) (.+?) and (subtract|add) (.+)$",
        lambda m: f"{m[1]} = ( {m[2]} ) " + ("-" if m[3] == "subtract" else "+") + f" ( {m[4]} )",
        s,
    )
    s = re.sub(r"^take (.+?) off (.+?) for (.+)$", r"\3 = ( \2 ) - ( \1 )", s)
    s = re.sub(
        r"^allow (.+?) (more|less) for (.+?) than for (.+)$",
        lambda m: f"{m[3]} = ( {m[4]} ) " + ("+" if m[2] == "more" else "-") + f" ( {m[1]} )",
        s,
    )
    s = re.sub(r"\b(?:a function of|following) (?=.+ (?:with|plus|minus|at) )", "from ", s)
    s = re.sub(
        r"\b(?:set|make|keep|drive) (.+?) (?:to |at |as )?(half|twice|double) ", r"\1 = \2 ", s
    )
    s = re.sub(r"\b(?:to be )?a linked copy of ", "= ", s)
    s = re.sub(r"\bto drive (.+?) one (?:to|for) one$", r"as \1", s)
    s = re.sub(
        r"^use (.+?) as the base for (.+?) and (add|subtract) (.+?) (?:to|from) it$",
        lambda m: f"{m[2]} = ( {m[1]} ) " + ("+" if m[3] == "add" else "-") + f" ( {m[4]} )",
        s,
    )
    if family in ("gears", "spindle", "transmission"):
        s = re.sub(r"^make (?:the )?key (.+) in width$", r"key width = \1", s)
    if family in ("vase", "ornament"):
        s = re.sub(r"\brelief height\b", "radial relief", s)
        s = re.sub(
            r"^give (?:the )?(foot|waist|shoulder|mouth|rim) a diameter (.+?) than (?:the )?(foot|waist|shoulder|mouth|rim)$",
            r"\1 diameter is \2 than \3 diameter",
            s,
        )
    if family == "plate":
        s = re.sub(r"^cut it to a depth of ", "pocket depth = ", s)
        s = re.sub(
            r"^(?:make|keep) (?:the )?plate (twice|half) as wide as it is thick$",
            r"width = \1 thickness",
            s,
        )
        s = re.sub(
            r"^(?:drive|derive|set) (?:the )?(?:pocket|recess) depth (?:off|from) (?:stock|plate) thickness so that (?:exactly )?("
            + NUM
            + r" (?:mm|cm)) of (?:material|metal|stock) (?:always )?remains (?:underneath|below)$",
            r"depth = thickness - \1",
            s,
        )
    s = re.sub(r"\b(?:a|one) quarter(?: of a)? (?:millimeter|millimetre)\b", "0.25 mm", s)
    s = re.sub(r"\b(?:a|one) half(?: of a| a)? (?:millimeter|millimetre)\b", "0.5 mm", s)
    s = re.sub(r"\b(?:an|one) eighth(?: of a)? (?:millimeter|millimetre)\b", "0.125 mm", s)
    s = re.sub(r"\bthree quarters of a (?:millimeter|millimetre)\b", "0.75 mm", s)
    s = re.sub(r"\b(?:in order )?to (?:control|drive) ", "to drive ", s)
    s = re.sub(r"\b(?:then |always )(?=(?:add|subtract|use|make|keep) )", "", s)
    s = re.sub(r"\b(?:one for one|one to one)$", "at 1 : 1", s)
    s = re.sub(r"^for (.+?) (?:use|take) ", r"\1 = ", s)
    s = re.sub(r"\b(?:with a positive offset of|by adding) ", "plus ", s)
    s = re.sub(r"\bthe (?:lower|upper) one$", lambda m: m[0][:-3] + "wall", s) if "wall" in s else s
    s = re.sub(r"\b(?:hub )?face width\b", "hub axial width", s) if family == "spindle" else s
    s = re.sub(r"\b(?:gear |mesh )backlash\b", "backlash", s)
    s = re.sub(
        r"\b(?:total fit gap|total assembly clearance|total assembly gap)\b", "total clearance", s
    )
    s = re.sub(r"\b(?:unadorned|plain|unfluted|mean) (?=\w+ od\b)", "", s)
    s = re.sub(r"^(?:have|let) ", "", s)
    s = re.sub(r"\b(?:by taking|by using) ", "from ", s)
    s = re.sub(r"^size (.+) as ", r"\1 = ", s)
    s = re.sub(r"^reduce (.+?) by (.+?) (?:for|to drive|to get) (.+)$", r"\3 = ( \1 ) - ( \2 )", s)
    s = re.sub(
        r"^(?:make |set |derive |drive |constrain |have |let |size |keep )(?=.+ (?:by (?:multiplying|dividing)|from|to track|to match|to follow|driven by|controlled by|follow|track) )",
        "",
        s,
    )
    s = re.sub(r"\b(?:width of (?:each|the) (?:square )?key|key width)\b", "square key side", s)
    s = re.sub(r"\b(?:equals|is equal to|must equal|shall equal|should equal) ", "= ", s)
    s = re.sub(r"([()%:])", r" \1 ", s)
    return " ".join(s.split())


def _factor_words(s):
    s = re.sub(r"\b(?:twice|double|two times)(?: the value of)? ", "2 * ", s)
    s = re.sub(r"\b(?:(?:one|a) )?half(?: of)? ", "0.5 * ", s)
    s = re.sub(r"^halve @$", "0.5 * @", s)
    s = re.sub(r"\b(?:multiplied by|times|x)\b", "*", s)
    # "divided by 1/2" names a single divisor. In contrast, chains
    # written with slash operators retain ordinary left associativity.
    require(not re.search(r"\d / [0-9.]+ (?:%|percent|per cent)", s))
    s = re.sub(r"\bdivided by (" + NUM + " / " + NUM + r")$", r"/ ( \1 )", s)
    s = re.sub(r"\bdivided by\b", "/", s)
    s = re.sub(r"\b(?:minus|less|reduced by)\b", "-", s)
    s = re.sub(r"\b(?:plus|increased by)\b", "+", s)
    s = re.sub(r"\b(?:percent|per cent)\b", "%", s)
    s = re.sub(r"(\d+ / \d+|0\.5) of (?=@|\()", r"\1 * ", s)
    s = re.sub(r"% (?:of |times )?(?=@|\()", "% * ", s)
    s = re.sub(r"\b(two|one)\b", lambda m: "2" if m[1] == "two" else "1", s)
    return s


def _formula(phrase):
    # "Use A as B" makes B dependent. Do not lose that direction when
    # stripping imperative verbs. A bare "A as B" is deliberately unresolved.
    if m := re.fullmatch(r"(?:please )?(?:use|take) (.+) (?:as|for) @", phrase):
        return m[1], True
    t = re.sub(equations._PREFIX, "", phrase)
    t = re.sub(equations._SUFFIX, "", t)
    t = re.sub(r"^@ (?:by |from )?subtracting (.+) from @$", r"@ = @ - ( \1 )", t)
    t = re.sub(r"^@ (?:by |from )?adding (.+) to @$", r"@ = @ + \1", t)
    t = re.sub(
        r"^@ (?:is )?(?:in )?(?:a )?(one|two|1|2) to (one|two|1|2) ratio to @$",
        r"@ = \1 / \2 * @",
        t,
    )
    t = re.sub(r"^@ (?:from|=) @ at one half scale$", "@ = @ / 2", t)
    t = re.sub(
        r"\b(?:to be|by) (dividing|multiplying) @ by (two|2)$",
        lambda m: "= @ " + ("/" if m[1] == "dividing" else "*") + " 2",
        t,
    )
    t = re.sub(r"^@ (?:to |should )?(?:match|track|follow|equal) ", "@ = ", t)
    t = re.sub(r"^@ (?:is )?(?:a linked copy of|constrained to match) ", "@ = ", t)
    t = re.sub(r"^@ (?:is |at |to )?(?:twice|double) @$", "@ = 2 * @", t)
    t = re.sub(r"^@ (?:is |at |to )?(?:half|one half)(?: of)? @$", "@ = @ / 2", t)
    # A ratio must explicitly give the controlled quantity first.
    if m := re.fullmatch(
        r"@ (?:from|=|follows?|to follow|to|is|driven by|controlled by) @ (?:at |in )?(?:(?:the |a )?(?:scale factor|ratio) of )?(one|two|"
        + NUM
        + r") (?:to|:) (one|two|"
        + NUM
        + r")(?: ratio)?",
        t,
    ):
        return f"{m[1]} / {m[2]} * @", False
    if m := re.fullmatch(
        r"@ (?:from|=|follows?|to follow|driven by|controlled by) @ at (a scale factor of )?("
        + NUM
        + r")( %| percent)?",
        t,
    ):
        if m[1] or m[3]:
            return m[2] + (" % " if m[3] else " ") + "* @", False
        return
    if m := re.fullmatch(r"@ (?:to )?drive @ at (" + NUM + r") (?:%|percent)", t):
        return m[1] + " % * @", True
    if m := re.fullmatch(
        r"@ (?:is |to |at |from |= )?@ (increased|reduced|decreased) by ("
        + NUM
        + r") (?:%|percent)",
        t,
    ):
        sign = "+" if m[1] == "increased" else "-"
        return f"( 1 {sign} {m[2]} % ) * @", False
    if m := re.fullmatch(
        r"@ (?:is |to |at |from |= )?("
        + NUM
        + r") (?:%|percent) (greater|more|larger|less|smaller|thinner|thicker) than @",
        t,
    ):
        sign = "+" if m[2] in ("more", "larger", "greater", "thicker") else "-"
        return f"( 1 {sign} {m[1]} % ) * @", False
    if m := re.fullmatch(r"@ (?:to |at |as |is |from |= )?(" + NUM + r") (?:%|percent) of @", t):
        return m[1] + " % * @", False
    if m := re.fullmatch(r"@ (?:from|is|to|=) @ with " + relations._Q + r" added", t):
        return f"@ + {m[1]} {m[2]}", False
    if m := re.fullmatch(r"@ (?:from|is|to|=) @ with a " + relations._Q + r" radial step down", t):
        return f"@ - 2 * {m[1]} {m[2]}", False
    # A named numerator supplies the dependent. Do not orient a bare ratio.
    if m := re.fullmatch(
        rf"@ (?:is |at |to )?(?:in )?(?:a |the )?(?:ratio (?:of )?)?({NUM}) : ({NUM}) (?:to|of|relative to) @",
        t,
    ):
        return f"{m[1]} / {m[2]} * @", False
    if m := re.fullmatch(
        r"@ (?:is |are |from |must be |should be |shall be |to be |to |= |at |equals? |is set to |is to be |to equal |follows? )(?:always )?(?:exactly )?(.+)",
        t,
    ):
        # "from" tells us that a dependency exists, without specifying
        # an operation. Copy requires an actual equality or copy directive.
        if m[1] == "@" and "from" in t:
            return
        return m[1], False
    if m := re.fullmatch(r"(.+) (?:for|to get|to obtain|to set|to give|to drive|to control) @", t):
        return m[1], True
    if m := re.fullmatch(r"for @ (?:, )?(?:use |take )?(.+)", t):
        return m[1], False


def _solve(family, text):
    """Solve only for a named dependent. Never infer direction from equality."""
    m = re.fullmatch(r"solve for (.+?) from (.+)", text)
    if m:
        name, formula = m.groups()
    elif m := re.fullmatch(r"solve (.+) for (.+)", text):
        formula, name = m.groups()
    else:
        return
    target = relations.field_name(family, name)
    reduced = equations._reduce(family, formula)
    if not target or not reduced or len(reduced[0]) != 2 or reduced[1].count("=") != 1:
        return
    (left, right), phrase = reduced
    if "gap" in (left, right) and not equations._explicit_gap(text):
        return
    lhs, rhs = map(str.strip, phrase.split("="))
    if target == right:
        left, right = right, left
        lhs, rhs = rhs, lhs
    if target != left:
        return
    # a*dependent + b = c*source + d
    one = _Formula(_factor_words(lhs)).parse()
    two = _Formula(_factor_words(rhs)).parse()
    require(one.length and two.length and one.slope > 0 and two.slope > 0)
    return _Term(True, two.slope / one.slope, (two.constant - one.constant) / one.slope).edge(
        left, right
    )


def read(family, quote):
    """Return one exact link or no reading. Never round a constant to fit."""
    if len(quote) > 512 or dimensions._qualified(quote) or bindings._UNCLEAR.search(quote):
        return
    s = _normalize(family, quote)
    if s.startswith("solve "):
        try:
            return _solve(family, s)
        except ValueError:
            return
    pair = equations._reduce(family, s)
    if not pair or len(pair[0]) != 2:
        return
    roles, phrase = pair
    if "radial step" in phrase and not set(roles) <= relations._DIAMETERS:
        return
    if "gap" in roles and not equations._explicit_gap(s):
        return
    if expr := _formula(phrase):
        formula, reverse = expr
        target, source = roles[::-1] if reverse else roles
        try:
            return _Formula(_factor_words(formula)).parse().edge(target, source)
        except ValueError:
            return
