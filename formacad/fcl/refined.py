"""Post-inspection revision. Keep both frozen readers available for exact comparison."""

import copy
import re
from dataclasses import replace

from .facts import NUMBERS, Ledger, convert_one, extract, has, marks, noun
from .ground import segment
from .spec import require


def ordered(f, p):
    """Two typed nouns must bind their corresponding measurements in text order."""
    s = p.quote.lower()
    amounts = marks(s)
    require(len(amounts) == 2)
    a, b = amounts
    header = s[: a.pos].strip(" ,:")
    header = re.sub(r"^(?:(?:set|keep|use|give|the|make|take|specify) )+", "", header)
    header = re.sub(r" (?:to|are|of|as|at|should be|must be)$", "", header)
    header = re.sub(r"\b(?:common |outward )", "", header)
    names = re.split(r"\s+and\s+|,\s*", header)
    require(len(names) == 2)
    labels = [noun(f, w) for w in names]
    require(len(set(labels)) == 2)
    require(
        re.fullmatch(
            r"[\s,0-9.]+(?:mm|cm)\s*(?:,|and)\s*[0-9.]+\s*(?:mm|cm)\s*,?\s*respectively",
            s[a.pos :],
        )
    )
    values = {}
    for k, m in zip(labels, (a, b), strict=True):
        v, e = convert_one(k, m, s, 0, p)
        values[k] = dict(e, binding=v, clause=p.quote)
    return values


def rewrite(f, s):
    """Typed equivalences. No substitution of values or citations."""
    s = s.lower().replace("’", "'")
    s = re.sub(r"\b(?:i haven't decided on|i'm torn between)\b", "choose between", s)
    s = s.replace("still to be decided", "undecided").replace("could be", "can be")
    s = re.sub(
        r"\b(?:haven't decided|choosing|i haven't settled) (?:on |between )?",
        "choose between ",
        s,
    )
    s = re.sub(r"\bdepths\b", "depth", s)
    s = s.replace("either ", "") if " or " in s and "side" not in s else s
    if f == "plate":
        s = s.replace("thick stock", "stock thickness")
        s = re.sub(
            r"^keep (\d+(?:\.\d+)? (?:mm|cm)) of stock under the pocket$",
            r"leave \1 of material underneath the pocket",
            s,
        )
    s = s.replace("for pocket diameter always use", "pocket diameter always equals")
    s = re.sub(
        r"^(?:add|make) a (?:centered|centred) circular pocket on top with diameter ",
        "centered top pocket diameter ",
        s,
    )
    s = re.sub(
        r"^(?:however thick the stock gets, )?i need (?=.+ of metal under the pocket$)",
        "leave ",
        s,
    )
    s = re.sub(r"\bmetal under the pocket$", "material underneath the pocket", s)
    s = re.sub(r"\b(stock|material) under the pocket$", r"\1 underneath the pocket", s)
    s = s.replace("shaft od", "shaft diameter").replace("shaft outside diameter", "shaft diameter")
    s = s.replace("always have a diameter", "always have diameter").replace(
        "shafts should always have diameter", "shaft diameter"
    )
    s = s.replace("axial width of the hub", "hub axial width")
    s = s.replace("hub axial width to half its od", "hub axial width to half the hub od")
    s = s.replace("on every resize", "when resized")
    s = re.sub(r"\b(size|set) (?:the )?", "set ", s)
    s = s.replace("larger in diameter than", "larger than")
    s = s.replace("the common module", "the module")
    s = s.replace("the shared gear face width", "the gear face width")
    s = s.replace("for the fixed shafts keep the diameter", "keep shaft diameter")
    s = re.sub(r"\b(total )?diametral bore clearance\b", "total clearance", s)
    if f in ("spindle", "gears", "transmission", "ornament", "vase"):
        s = re.sub(
            r"\b(mm|cm) (under|below|over|above) (?=(?:the )?(?:foot|mouth|wall|shaft|bore|journal|upper wall|lower wall|seat)\b)",
            lambda m: m[1] + (" larger than " if m[2] in ("above", "over") else " smaller than "),
            s,
        )
    s = s.replace("square keys measure", "square keys").replace("on each edge", "on a side")
    s = s.replace("across the hub axially", "hub axial width")
    s = s.replace("give the hub an outside diameter of", "hub outside diameter equals")
    s = s.replace("the hub controls the shaft", "the hub drives the shaft")
    s = s.replace("speed increase", "speed change")
    s = s.replace("drive it with", "driver with")
    s = s.replace("for the unfluted outline", "before fluting")
    s = s.replace("outside diameter of the foot", "outside foot diameter")
    s = s.replace("must remain half that", "must stay half the")
    s = s.replace("radial bulge at mid-height equal", "radial bulge equal")
    s = s.replace("radial relief to always equal", "radial relief equals")
    s = s.replace("the lower one", "the lower wall").replace("the upper one", "the upper wall")
    s = s.replace("twice as thick as", "twice").replace("plan a fluted vase", "make a fluted vase")
    s = s.replace("radial wall at the rim", "upper radial wall")
    s = re.sub(
        r"\b(radial wall thickness) at the cavity floor\b",
        "lower radial wall thickness",
        s,
    )
    s = s.replace("push the profile out radially by", "radial bulge")
    s = re.sub(r"\bthrough (?=\d+(?:\.\d+)? (?:degrees|deg)\b)", "by ", s)
    s = s.replace("flute amplitude in the radial direction", "radial flute amplitude")
    s = re.sub(r"\b(?:axial )?width of the hub\b", "hub axial width", s)
    s = re.sub(
        r"^(?:for|derive) (.+?) (?:by )?subtract(?:ing)? (\d+(?:\.\d+)? (?:mm|cm)) from (.+)$",
        r"\1 follows \3 minus \2",
        s,
    )
    return s


def rebuild(f, text):
    original = tuple(segment(text))
    parts = []
    ordered_facts = {}
    for p in original:
        if has("respectively", p.quote):
            facts = ordered(f, p)
            require(not (set(facts) & ordered_facts.keys()))
            ordered_facts.update(facts)
            # Width and outside diameter overlap lexically. Expand to unambiguous single-role clauses.
            names = {
                "face": "face width",
                "hub": "hub OD",
                "shaft": "shaft diameter",
                "seat": "journal diameter",
                "diameter": "pocket diameter",
            }
            s = ", ".join(f"{names.get(k, k)} {e['literal']} {e['unit']}" for k, e in facts.items())
        else:
            s = rewrite(f, p.quote)
        require(NUMBERS.findall(p.quote.lower()) == NUMBERS.findall(s) and len(segment(s)) == 1)
        parts.append(s)
    ledger = extract(f, "; ".join(parts))
    r = ledger.plan
    evidence = copy.deepcopy(ledger.evidence)
    for k, e in ordered_facts.items():
        require(evidence[k]["binding"] == e["binding"] and evidence[k]["sentence"] == e["sentence"])
    for k, e in evidence.items():
        p = original[e["sentence"] - 1]
        if "literal" in e:
            a = marks(parts[p.index - 1])
            b = marks(p.quote.lower())
            require(len(a) == len(b))
            (m,) = [z for m, z in zip(a, b, strict=True) if m.pos == e["offset"]]
            require(e["literal"] == m.raw)
            e.update(offset=m.pos, absolute=m.pos + p.start)
        e["quote"] = p.quote
    return Ledger(replace(r, spans=original), evidence)
