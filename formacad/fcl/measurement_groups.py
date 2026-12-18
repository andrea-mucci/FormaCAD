"""Read a coordinated list only if every fragment has one consistent interpretation."""

import re
from fractions import Fraction
from functools import lru_cache

from . import bindings, dimensions, equations, relations
from .evidence_check import LENGTH_UNITS, decimal
from .spec import FIELDS, NUM, UNITS

_SPLIT = re.compile(r",\s*(?:(?:and|then|with) )?|\s+(?:and|with|using|by) ")
_PREFIX = re.compile(
    r"^(?:please )?(?:(?:build|model|draw|design|make|create|start with|start|lay out|"
    r"cut|turn|machine|lock|fix|specify|set|keep|take|use|allow|provide|give it|call out|"
    r"leave|measure|measuring|choose|i want|i need|my|add|give|fit|hold|put|it has|give the gears|give both gears) )?"
    r"(?:(?:the|a|an|both|its|each) )?"
)
# These are family subjects, not a license to discard an unknown introduction.
_SUBJECT = {
    "plate": r"(?:rectangular )?(?:(?:fixture|tooling|test) )?plate",
    "gears": r"(?:(?:meshing |a )?pair of |two )?(?:straight |external )?(?:spur )?gears?(?: pair)?(?: on fixed shafts)?",
    "transmission": r"(?:small )?(?:keyed )?(?:gear |spur |geared )?transmission(?: on keyed shafts)?",
    "spindle": r"(?:short |keyed )?spindle(?: assembly| and hub| with a keyed hub)?",
    "ornament": r"(?:decorative |open |ribbed |hollow )*ornament",
    "vase": r"(?:(?:hollow |fluted )?vase)",
}


def _label(f, s):
    if f == "plate":
        s = re.sub(
            r"^(?:(?:centered|centred|central|top|round|circular|blind) )+(pocket|recess) ",
            r"\1 ",
            s,
        )
    elif f in ("spindle", "gears", "transmission"):
        s = re.sub(r"^(?:wide keys?|key width)$", "square key side", s)
        s = re.sub(
            r"^(?:total (?:assembly |fit )?(?:allowance|gap|clearance)|clearance in total)$",
            "total clearance",
            s,
        )
        s = re.sub(r"^(?:mesh|gear) backlash$", "backlash", s)
        s = re.sub(r"^spur gear module$", "gear module", s)
        s = re.sub(r"^(?:diameter shafts?|shafts? in diameter)$", "shaft diameter", s)
        s = re.sub(r"^(?:gear )?bores?$", "bore diameter", s)
    else:
        s = re.sub(
            r"^(?:across |diameter |at )(?:the )?(foot|mouth|rim|waist|shoulder)$",
            r"\1 diameter",
            s,
        )
        s = re.sub(r"^(?:tall|high)$", "height", s)
        s = re.sub(r"^(?:base |solid )?floor$", "floor thickness", s)
        s = re.sub(r"^walls$", "wall", s)
        s = re.sub(r"^(?:outward |radial )?(?:rib )?relief(?: height)?$", "rib relief", s)
    return bindings._owned(f, s)


def _quantity(f, s):
    # The *entire* remainder has to be a measurement name.
    matches = list(re.finditer(rf"(?<![\w.]){relations._Q}\b", s))
    if len(matches) != 1:
        return
    m = matches[0]
    left, right = s[: m.start()].strip(), s[m.end() :].strip()
    if left and right:
        if right in ("thick", "wide", "in diameter", "diameter", "high"):
            suffix = {
                "thick": "thickness",
                "wide": "width",
                "in diameter": "diameter",
                "diameter": "diameter",
                "high": "height",
            }[right]
            left = re.sub(r" (?:is|are|to|of)$", "", left)
            if not (left.endswith(suffix) or (suffix == "thickness" and left in ("floor", "wall"))):
                left += " " + suffix
        else:
            return
    if left:
        label = re.sub(
            r" (?:to|of|at|is|are|fixed at|set to|measures|measuring|will be|must be|should be)$",
            "",
            left,
        )
    else:
        label = re.sub(r"^(?:for the |at the |of the |of |for |on |in )", "", right)
    label = _label(f, label)
    # Never infer the convention on a fit from a plausible magnitude.
    candidates = {
        k
        for k, variants in dimensions._terms(f).items()
        if UNITS[k] == "mm" and any(rx.fullmatch(label) for rx in variants)
    }
    if len(candidates) != 1:
        return
    k = candidates.pop()
    if (k == "gap" and not equations._explicit_gap(label)) or (
        k == "diameter" and "pocket" not in label and "recess" not in label
    ):
        return
    if k in ("shaft", "bore", "seat", "hub") and not re.search(r"\b(?:diameters?|od)\b", label):
        return
    return [(k, decimal(Fraction(m["n"]) * LENGTH_UNITS[m["u"]]))]


def _part(f, s, reader):
    if not s:
        return
    if found := reader(f, s):
        return found
    s = _PREFIX.sub("", s)
    s = re.sub(r"^it (?=\d)", "", s)
    s = re.sub(r"^fixed (?=(?:plate )?thickness)", "", s)
    if f in ("vase", "ornament"):
        m = re.fullmatch(
            r"(?:wind |wrap )?(\d+) (flutes|ribs|bands) (?:turning |twisting )?through ("
            + NUM
            + r") degrees",
            s,
        )
        if m and m[2] in FIELDS[f]:
            return [(m[2], m[1]), ("twist", m[3])]
        s = re.sub(r"^wrap (?=\d+ ribs around it)", "", s)
        s = re.sub(
            r"^(?:a |an )?(" + NUM + r" (?:mm|cm)) (?:high|tall) (?:vase|ornament)$", r"\1 high", s
        )
        s = re.sub(r"^(?:flutes?|ribs?) (?:of |with )", "", s)

    s = re.sub(
        rf"^(?:{_SUBJECT[f]}) (?:with |using |of |needs |uses |is )?(?:a |an )?(?=\d|module\b|shaft diameter\b)",
        "",
        s,
    )
    s = re.sub(r"^(?:a |an |the |with |both with |using )", "", s)
    if f in ("gears", "transmission"):
        if m := re.fullmatch(r"(\d+) teeth (?:driving|drive) (\d+)(?: teeth)?", s):
            return [("driver", m[1]), ("driven", m[2])]
        m = re.fullmatch(
            r"(?:(\d+)(?:-tooth| tooth| teeth on| teeth|(?= (?:input|driver|driving|pinion|output|driven|follower) teeth)) (?:the )?(input|driver|driving|pinion|output|driven|follower)(?: (?:gear|wheel)| teeth)?|(driver|driven|input|output)(?: gear| wheel)? (?:has )?(\d+) teeth)",
            s,
        )
        if m:
            role = m[2] or m[3]
            return [
                (
                    "driver" if role in ("driver", "input", "driving", "pinion") else "driven",
                    m[1] or m[4],
                )
            ]
    if f in ("vase", "ornament"):
        m = re.fullmatch(r"(\d+) (?:raised |spiral )?(flutes|bands|ribs)(?: around it)?", s)
        if m and m[2] in FIELDS[f]:
            return [(m[2], m[1])]
        m = re.fullmatch(
            r"(?:(?:overall |total )?twist(?: of | through | is )|twisting through )?("
            + NUM
            + r") (?:deg|degrees)(?: of (?:total )?twist)?",
            s,
        )
        if m and "twist" in s:
            return [("twist", m[1])]
    return _quantity(f, s)


def grouped(f, quote, reader):
    if dimensions._qualified(quote) or bindings._UNCLEAR.search(quote):
        return
    s = relations._plain(quote)
    if f == "plate" and re.search(
        r"\b(?:tool|cutter|drill|boss|hole|end mill|fixture recess)\w*\b", s
    ):
        return
    s = re.sub(r"^keep (?:the )?(?:two )?(?:remaining )?dimensions linked using (?=.+?=)", "", s)
    s = re.sub(r"^excluding (?:the )?(?:ribs|flutes), ", "", s) if f in ("vase", "ornament") else s
    if f in ("vase", "ornament"):
        s = re.sub(
            r"^((?:use )?\d+ (?:raised |spiral )?(?:flutes|ribs)) of (?:radial )?amplitude ",
            r"\1 and radial amplitude ",
            s,
        )
        s = re.sub(
            r"\b(twisting|turning) through (" + NUM + r") degrees", r"and twist \2 degrees", s
        )
        s = re.sub(r"\bover a total height of ", "and height ", s)
        s = re.sub(r"\btapering to a (?:mouth|rim) diameter of ", "and mouth diameter ", s)
    splits = list(_SPLIT.finditer(s))
    if len(splits) > 12:
        return

    # A connector can belong to a compound noun or an operator. Explore
    # all full partitions. Reject disagreements even if one reads more fields.
    @lru_cache(maxsize=None)
    def parse(i):
        answers = set()
        start = splits[i - 1].end() if i else 0
        for j in range(i, len(splits) + 1):
            end = splits[j].start() if j < len(splits) else len(s)
            piece = s[start:end].strip()
            if not piece:
                continue
            if vals := _part(f, piece, reader):
                tails = parse(j + 1) if j < len(splits) else ((),)
                for tail in tails:
                    answer = tuple(sorted((*vals, *tail)))
                    answers.add(answer)
                    if len(answers) > 1:
                        return answers
        return answers

    readings = parse(0)
    if len(readings) > 1:
        raise ValueError("conflicting group interpretations")
    if readings:
        return readings.pop()
