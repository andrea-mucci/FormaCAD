"""Exploratory grammar after the prospective comparison. Original text veto comes first."""

import re
from dataclasses import replace

from . import composition
from .decision import FAIL
from .facts import has, marks, noun
from .ground import segment
from .spec import require

UNSET = r"undecided|unspecified|unconfirmed|not decided|to be supplied|not settled|pending|if needed|tentative|provisional"

SHAPE = r"annular|square|rectangular|triangular|elliptical|oval|oblong|tapered"

S = composition.SIZES


def check(f, text, reply=""):
    """Veto against the raw source even if the old parser would have succeeded."""
    for p in segment(text):
        require(
            not re.search(
                r"\b[+-]?\d+(?:\.\d+)? +(?:cm|mm) +(?:still +)?(?:unconfirmed|unspecified|pending|tentative)\b",
                p.quote,
                re.I,
            )
        )
        s = re.sub(r"[\s,:-]+", " ", p.quote.lower().replace("’", "'"))
        if has(UNSET, s):
            require(
                not reply
                and (
                    not marks(s)
                    or (len(marks(s)) == 2 and has("or|choose between|undecided between", s))
                )
            )
        require(
            not has(
                r"if needed|optional|approximate(?:ly)?|around (?=\d)|or more|or less|possibly|alternatively|if required|clockwise|cancel|instead|should i",
                s,
            )
        )
        if f == "plate":
            require(
                not has(
                    r"annular|(?:rectangular|square|oval|tapered|triangular)(?: \w+){0,3} (?:cut|pocket|recess)|(?:cut|pocket|recess) (?:is |must be |should be )?(?:"
                    + SHAPE
                    + r")|(?:pocket|recess) (?:and|with) (?:a |an )?(?:cut|pocket|recess)|and (?:a|another) (?:\w+ )?(?:recess|pocket)",
                    s,
                )
            )
            require(
                not has(
                    r"(?:pocket|recess|cut)(?:'s)? (?:is |of |measures |must be |should be )?"
                    + S
                    + r" (?:wide|thick|long|high|tall|in width)|(?:length|width|thickness) (?:for|of|across|on|at) (?:the )?(?:cut|recess|pocket)",
                    s,
                )
            )
        if f in ("spindle", "gears", "transmission"):
            bad = r"bearings?|journals?|seats?|keyways?|bores?|shafts?|axles?"
            dim = r"width|thickness|wide|length|height|depth"
            require(
                not has(
                    r"(?:"
                    + bad
                    + r")(?:'s)? (?:axial |overall |radial |envelope |face )?(?:"
                    + dim
                    + r")|(?:"
                    + dim
                    + r") (?:for|on|of|across) (?:the )?(?:"
                    + bad
                    + r")|(?:outside|outer|radial) (?:hub )?width|(?:radial|axial) (?:hub )?diameter|(?:outside|outer) bore diameter|tooth width|bore shaft|backlash per gear|bearing key|hub seat diameter",
                    s,
                )
            )
            require(
                not has(
                    r"(?:keyway|bearing|journal|seat|shaft|bore) (?:is |measures )?"
                    + S
                    + r" (?:wide|thick|high|tall|long|deep)",
                    s,
                )
            )
            if reply == "face":
                require(not has(bad + "|radial|keys?|diameter|radius|teeth|gap|play|module", s))
        if f in ("vase", "ornament"):
            require(
                not has(
                    r"axial (?:flute |rib )?(?:amplitude|relief|wall)|(?:foot|mouth|waist|shoulder|lip) (?:width|height|depth|thickness)|twist at the base|per (?:rib|flute)",
                    s,
                )
            )


def transform(f, s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"\b(?:i'm considering|i'm choosing between)\b", "choose between", s)
    s = re.sub(r"^shape (?:a |an )", "make a ", s)
    s = s.replace("with no choice made yet", "undecided")
    s = s.replace("free-running", "running freely").replace("two-shaft", "two shafts")
    s = s.replace("hub's", "hub").replace("radial rib relief", "radial relief")
    s = s.replace("total clearance in bores and keyways", "total clearance")
    s = s.replace("flute amplitude radially", "radial flute amplitude")
    s = s.replace("at both bearings track", "tracks")
    s = s.replace("using mean outside", "with mean outside")
    s = re.sub(r"\b(?:using|starting with)\b", "with", s)
    s = re.sub(r"\b(?:midside|midheight)\b", "mid height", s)
    s = re.sub(r"\b(?:repeating|repeat)\b", "with", s)
    s = re.sub(r"(?<=diameter )another (?=\d)", "", s)
    s = re.sub(r"\b(?:hub )?axial width of the hub\b", "hub axial width", s)
    s = re.sub(r"\bby adding (" + S + r") to (.+)$", r"follows \2 plus \1", s)
    s = re.sub(r"\bby taking (" + S + r") off (.+)$", r"follows \2 minus \1", s)
    s = re.sub(r"\bwith (" + S + r") added\b", r"plus \1", s)
    s = re.sub(
        r"\b("
        + S
        + r") (under|below|above|over) (?=(?:the )?(?:gear|shaft|face|bore|hub|bearing seat|journal|foot|floor|lower|upper|waist|mouth|shoulder|radial|total)\b)",
        lambda m: m[1] + (" larger than " if m[2] in ("above", "over") else " smaller than "),
        s,
    )
    s = re.sub(r"\b(?:set |keep )?the side of its square key\b", "square key size", s)
    s = re.sub(r"\bthe rim a radial wall\b", "upper radial wall", s)
    s = re.sub(r"\bdrive with (?=\d+ teeth)", "driver with ", s)
    s = re.sub(r"\bdri(?:ving|ves) a gear with (?=\d+ teeth)", "and output with ", s)
    s = re.sub(
        r"\b(?:drive|set) (.+?) from (.+?) by adding (" + S + r")$",
        r"\1 follows \2 plus \3",
        s,
    )
    s = re.sub(r"\b(?:make|set) (.+?) equal to (.+)$", r"\1 equals \2", s)
    # Split two explicit constraints at a conjunction, without inventing a new sentence.
    s = re.sub(r"(?<=diameter) and (?=(?:the )?(?:face width|shaft diameter) \d)", ", ", s)
    return s


def extended(text):
    """Retain original sentence indices and character offsets through normalization."""
    parts = tuple(segment(text))
    possible = []
    for f in composition.FIELDS:
        if not has(composition.NAMES[f], text):
            continue
        try:
            composition.safe(f, text)
            normalized = []
            explicit = []
            for p in parts:
                s = transform(f, p.quote)
                m = re.fullmatch(r"(.+?) (?:still )?(?:to be supplied|unspecified|undecided)", s)
                if m and not marks(s):
                    explicit.append(noun(f, m[1].removeprefix("common ")))
                    s = {
                        "plate": "rectangular plate",
                        "ornament": "ornament",
                        "transmission": "spur transmission",
                        "gears": "spur gears",
                        "vase": "fluted vase",
                        "spindle": "keyed spindle",
                    }[f]
                require(re.findall(r"\d+(?:\.\d+)?", s) == re.findall(r"\d+(?:\.\d+)?", p.quote))
                normalized.append(s)
            ledger = composition.compile_ledger(f, "; ".join(normalized))
            r = ledger.plan
            require(not explicit or explicit == [r.missing])
            for k, e in ledger.evidence.items():
                i = e["sentence"] - 1
                src = parts[i]
                e["clause"] = src.quote
                if "literal" in e:

                    def digits(s):
                        return [x for x in marks(s.lower()) if x.raw[0].isdigit()]

                    before, after = digits(src.quote), digits(normalized[i])
                    require(len(before) == len(after))
                    (m,) = [
                        x
                        for x, y in zip(before, after, strict=True)
                        if y.pos == e["offset"] and x.unit == y.unit and x.raw == e["literal"]
                    ]
                    e.update(offset=m.pos, absolute=src.start + m.pos)
            possible.append(replace(ledger, plan=replace(r, spans=parts)))
        except FAIL:
            continue
    (result,) = possible
    return result
