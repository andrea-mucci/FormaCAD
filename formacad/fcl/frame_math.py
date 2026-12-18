"""Interpret typed slots. This stage cannot search a request for feature names."""

import re
from fractions import Fraction

from . import algebra, equations, relations
from .evidence_check import LENGTH_UNITS, decimal
from .parametric import Equation
from .spec import NUM, UNITS, expr, require


def _literal(field, pattern):
    unit = UNITS[field]
    if unit == "count":
        suffix = r"(?: (?:tooth|teeth))?" if field in ("driver", "driven") else ""
        number = r"([0-9]{1,6})" + suffix
    elif unit == "deg":
        number = "(" + NUM + r") (?:deg|degrees?|°)"
    else:
        number = relations._Q
    for template in (
        r"@ (?:(?:=|:|is|are|to|of|at|as|through|has|have|gets|takes|with|measures?|is set to|must be|fixed at|will be|should be) )?{}",
        r"{} (?:(?:in|of|at|on|for|as) )?@",
    ):
        m = re.fullmatch(template.format(number), pattern)
        if m:
            value = m[1] if unit != "mm" else decimal(Fraction(m["n"]) * LENGTH_UNITS[m["u"]])
            return expr(field, value)


def _relationship(frame, source):
    """Require the operator production to agree with the prior direction."""
    p = frame.pattern
    p = re.sub(r"^@ (?:equal|equal to) @$", "@ = @", p)
    p = re.sub(r"^@ (?:is )?(?:exactly )?(?:twice|double) @$", "@ = 2 * @", p)
    p = re.sub(r"^@ (?:is )?(?:exactly )?half @$", "@ = 0.5 * @", p)
    p = re.sub(r"^@ (?:shall|should|must) (match|equal) ", r"@ \1 ", p)
    p = re.sub(r"^@ (?:is )?(?:by )?(adding|subtracting) ", r"@ by \1 ", p)
    p = re.sub(r"^(?:use |take )?(.+) to (?:define|determine|size) @$", r"\1 to get @", p)
    p = re.sub(r"^for @ (?:take|use) ", "@ = ", p)
    p = re.sub(r"^@ (?:as|at) (?=(?:half|twice|double) )", "@ = ", p)
    p = re.sub(
        r"^@ (?:is |to )?([0-9.]+ (?:mm|cm)) (?:more|greater|larger) than @$", r"@ = @ + \1", p
    )
    p = re.sub(r"^@ (?:is |to )?([0-9.]+ (?:mm|cm)) (?:less|smaller) than @$", r"@ = @ - \1", p)
    p = re.sub(r"^@ : ", "@ = ", p)
    p = re.sub(r"^for @ , ", "for @ ", p)
    p = re.sub(r"^@ (?:shall|should|must) (?:be|equal) ", "@ = ", p)
    p = re.sub(r"^@ (?:to |is to )?be ", "@ = ", p)
    p = re.sub(r"^@ (?:to )?(?:stay|remain|stays|remains) ", "@ = ", p)
    p = re.sub(r"^@ (?:is )?(?:equal to|equals|tracks|matches) ", "@ = ", p)
    p = re.sub(r"^@ (?:is )?(?:a )?(?:linked )?copy of @$", "@ = @", p)
    p = re.sub(r"^@ (?:drives|controls|determines) @ at ", "@ to drive @ at ", p)
    p = re.sub(r"^@ (?:from|based on) @ (plus|minus) ", r"@ = @ \1 ", p)
    p = re.sub(r"^@ (?:is |to |at |the )?(?:one )?half (?:of )?@$", "@ = @ / 2", p)
    p = re.sub(r"^@ (?:is |to |at )?twice @$", "@ = 2 * @", p)
    p = re.sub(r"^@ to (?:match|equal) ", "@ = ", p)
    p = re.sub(r"^@ (?:equal|match) ", "@ = ", p)
    p = re.sub(r"^(?:constrain|link) @ (?:to|at) ", "@ = ", p)
    p = re.sub(r"^@ (?:at |to )?(?=\d+(?:\.\d+)? (?:%|percent) of )", "@ = ", p)
    p = re.sub(r"^@ (?:at |to )?([0-9.]+ / [0-9.]+) of @$", r"@ = \1 * @", p)
    p = re.sub(
        r"^@ (?:is )?@ (?:with|by) (.+?) (added|subtracted)$",
        lambda m: "@ = @ " + ("+" if m[2] == "added" else "-") + " ( " + m[1] + " )",
        p,
    )
    p = re.sub(
        r"^@ (?:is )?@ (?:with )?(?:an? )?(positive|negative) offset of (.+)$",
        lambda m: "@ = @ " + ("+" if m[1] == "positive" else "-") + " ( " + m[2] + " )",
        p,
    )
    t = re.sub(equations._PREFIX, "", p)
    require(relations._compatible(frame.target, source, t))
    require("radial step" not in t or {frame.target, source} <= relations._DIAMETERS)
    answers = set()
    if found := algebra._formula(p):
        formula, reverse = found
        if reverse == frame.reverse:
            try:
                term = algebra._Formula(algebra._factor_words(formula)).parse()
                answers.add(term.edge(frame.target, source))
            except ValueError:
                pass
    groups = (relations._REVERSED,) if frame.reverse else (relations._RULES, equations._EXTRA_RULES)
    for rules in groups:
        for regex, op in rules:
            for form in {p, t}:
                if m := re.fullmatch(regex, form):
                    if op in ("+", "-"):
                        suffix = op + decimal(Fraction(m["n"]) * LENGTH_UNITS[m["u"]])
                    else:
                        suffix = op
                    answers.add(Equation.parse(frame.target, source + suffix))
    require(len(answers) == 1)
    return answers.pop().binding


def interpret(frame):
    """Return one literal/link or two equally scoped alternatives. Never guess."""
    try:
        if frame.sources:
            return tuple(_relationship(frame, k) for k in frame.sources)
        value = _literal(frame.target, frame.pattern)
        if value:
            return (value,)
    except ValueError:
        pass
    return ()
