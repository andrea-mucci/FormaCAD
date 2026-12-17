"""Source-side operation contracts. The parser sees no candidates or numeric targets."""

import re
from dataclasses import dataclass, replace
from fractions import Fraction

from .evidence_check import decimal
from .ground import segment
from .obligations import Issue, plain
from .phrases import compile_source, protect
from .relations import field_name, parse_edge
from .spec import FIELDS, NUM, expr, require
from .witness import has


@dataclass(frozen=True)
class Claim:
    field: str
    binding: str
    basis: str
    phrase: str


@dataclass(frozen=True)
class Clause:
    surface: str
    claims: tuple = ()
    requirements: tuple = ()


LABEL = {
    "shaft": "shaft diameter",
    "seat": "journal diameter",
    "hub": "hub outside diameter",
    "bore": "common bore diameter",
    "face": "common face width",
    "gap": "total bore and keyway clearance",
    "key": "square key side",
    "backlash": "total circular backlash",
    "module": "gear module",
    "length": "plate length",
    "width": "plate width",
    "thickness": "plate thickness",
    "diameter": "pocket diameter",
    "depth": "pocket depth",
    "height": "overall height",
    "lower": "lower radial wall thickness",
    "upper": "upper radial wall thickness",
    "wall": "radial wall thickness",
    "floor": "floor thickness",
    "amplitude": "radial amplitude",
    "swell": "radial swell",
    "relief": "radial rib relief",
    **{k: k + " diameter" for k in ("foot", "mouth", "waist", "shoulder")},
    "driver": "driver teeth",
    "driven": "driven teeth",
    "bands": "axial cycles",
    "flutes": "flute count",
    "ribs": "rib count",
}

COUNT = {
    "driver": r"(?:driver|input|driving)(?: gear)?(?: teeth| tooth count)?",
    "driven": r"(?:driven|output|follower)(?: gear)?(?: teeth| tooth count)?",
    "flutes": r"(?:number of (?:twisted )?flutes|flute count|(?:twisted )?flutes)",
    "ribs": r"(?:number of (?:crossing )?ribs|rib count|(?:crossing |interlaced )?ribs)",
    "bands": r"(?:(?:number of )?(?:axial )?(?:bands|cycles)|(?:axial )?(?:band|cycle) count)",
}

PREFIX = r"^(?:please )?(?:(?:set|take|specify|use|make|allow|keep|give|fit|install|choose) )?(?:(?:a|an|the) )?"

COPULA = r"(?:(?:is|measures|at|to|of|has|must be|should be|shall be|is to be) )?"

SIZE = rf"({NUM}) *(mm|cm)"

PROPERTIES = {
    "plate": {
        "pocket.position": "center",
        "pocket.entry": "top",
        "pocket.form": "blind round",
    },
    "gears": {
        "mesh.type": "external spur",
        "gear.mount": "free",
        "shaft.support": "fixed",
        "bore.axis": "concentric",
        "gear.module": "shared",
    },
    "spindle": {
        "hub.mount": "keyed",
        "hub.body": "one piece",
        "journal.diameter": "shared",
        "bearing.layout": "both ends",
    },
    "transmission": {
        "gear.mount": "keyed",
        "mesh.type": "external spur",
        "shaft.axes": "parallel",
        "gear.per_shaft": 1,
        "key.per_shaft": 1,
        "bearing.per_shaft": 2,
        "clip.per_shaft": 2,
    },
    "vase": {
        "pattern.form": "flutes",
        "pattern.extent": "full height",
        "pattern.surface": "outside",
        "pattern.direction": "ccw from above",
        "profile.basis": "mean",
    },
    "ornament": {
        "pattern.form": "crossing ribs",
        "pattern.extent": "full height",
        "pattern.surface": "outside",
        "pattern.direction": "ccw from above",
        "profile.basis": "before relief",
    },
}

QUANTITIES = {"one": 1, "two": 2, "three": 3, "four": 4, "a": 1, "an": 1}


def scope(f, p):
    """Reject explicit geometry contrary to a kernel, even inside a dimension."""
    s = plain(p.quote)
    req = []

    def expect(prop, value):
        if PROPERTIES[f].get(prop) != value:
            raise Issue("incompatible " + prop, p.index, p.quote)
        req.append((prop, value))

    if f in ("vase", "ornament"):
        if has(r"inside|interior|inner|internal|inward|inwards", s) and has(
            r"flut\w*|rib\w*|pattern|relief", s
        ):
            expect("pattern.surface", "inside")
        if has(
            r"(?:bottom|underside) view|from (?:underneath|below|beneath)|looking up|(?:rim|mouth|top) (?:down )?(?:back )?to (?:the )?(?:foot|base|bottom)|downwards?|clockwise(?![a-z])|cw",
            s.replace("counter clockwise", "counterclockwise"),
        ):
            expect("pattern.direction", "different")
        if (
            has(
                r"(?:at|over|including|to|across|with) (?:the )?(?:outermost |raised )?(?:peaks?|crests?|ribs?|flutes?|decoration)|peak to peak|crest to crest",
                s,
            )
            and has(r"diameters?|radius|od|profile", s)
            and not has("from (?:the )?mean profile to", s)
        ):
            expect("profile.basis", "crest")
        if has(
            r"stop short|fade out|restricted|portion|limited to|middle (?:band|section)|partial|except|ending (?:at|before)|beginning at (?:the )?(?:waist|shoulder)|one side",
            s,
        ):
            expect("pattern.extent", "partial")
        if has("halfway up", s) and not has("bulge|swell", s):
            expect("pattern.extent", "partial")
        if has(
            r"full height|entire height|from (?:the )?(?:foot|base|bottom) to (?:the )?(?:rim|mouth|top)",
            s,
        ) and has("pattern|flutes|ribs|relief", s):
            expect("pattern.extent", "full height")
        if has(r"ccw|counterclockwise|anticlockwise|counter clockwise", s):
            expect("pattern.direction", "ccw from above")
        if has(r"crossing ribs|interlaced ribs", s):
            expect("pattern.form", "crossing ribs")
    elif f == "plate":
        if has(
            r"(?:round|disc|disk|triangular|circular|square|oval) (?:stock|plate|slab|blank)|plate (?:is|must be) (?:round|circular|oval|square)",
            s,
        ):
            raise Issue("stock must be rectangular", p.index, p.quote)
        if has(
            r"bottom face|lower face|from (?:the )?(?:back|rear|side|underside)|both (?:sides|faces)|through (?:cut|pocket|recess)|break through",
            s,
        ):
            expect("pocket.entry", "other")
        if has(r"eccentric|offset|off cent\w*|beside|towards? (?:the )?(?:edge|corner)", s):
            expect("pocket.position", "other")
        if has("pocket|recess", s):
            if has("centred|centered|central|centrally|middle|centre|center", s):
                expect("pocket.position", "center")
            if has("top|upper face", s):
                expect("pocket.entry", "top")
    else:
        if (
            has(r"equal|unequal|different|larger|smaller|identical|same", s)
            and has(r"diameters|modules|widths|bores|clearances", s)
            and has(r"different|unequal|differ|vary|distinct|mismatched", s)
        ):
            raise Issue("nonuniform shared feature", p.index, p.quote)
        if has(
            r"(?:radial|axial|per side|per flank|per tooth) (?:circular )?backlash|backlash (?:of )?(?:[0-9.]+ (?:mm|cm) )?(?:per|on each|at each)|axial (?:fit )?clearance|axial play",
            s,
        ):
            raise Issue("unsupported fit basis", p.index, p.quote)
        if (
            has(r"per side|each side|radial clearance", s)
            and has("diametral|diametrical|total (?:bore and keyway )?clearance", s)
            and not has("backlash", s)
        ):
            raise Issue("conflicting fit basis", p.index, p.quote)
        if f == "spindle" and has(
            r"(?:same|single|one) (?:shaft )?(?:end|side)|both (?:at|on) (?:the )?(?:left|right|front|back)|next to each other",
            s,
        ):
            expect("bearing.layout", "same end")
        if f in ("gears", "transmission"):
            if has(
                r"(?:on|share|sharing|around|to) (?:a |one |the )?(?:common|shared|same|single|one) (?:fixed |main )?shaft(?! (?:diameter|od|size|radius))",
                s,
            ):
                raise Issue("shared gear axis", p.index, p.quote)
            if has(
                r"(?:same|matching|equal|identical|unequal|different) (?:number of teeth|tooth counts?|teeth)|(?:tooth counts?|teeth) (?:are|must be) (?:the )?(?:same|equal|different)",
                s,
            ):
                # Integer counts are literal-only. Equality between the two gears
                # is a persistent constraint this grammar cannot maintain.
                raise Issue("tooth count relationship", p.index, p.quote)
        if f in ("gears", "transmission"):
            if has(
                "eccentric|off axis|displaced|non concentric|oblique|skew|coaxial shafts|intersecting shafts|crossed shafts|perpendicular shafts",
                s,
            ):
                raise Issue("incompatible axis", p.index, p.quote)
            if has("internal (?:spur )?(?:gears?|mesh)|internal teeth", s):
                expect("mesh.type", "internal")
            if has("fixed (?:on|to) (?:their |the )?shafts|keyed (?:gears?|wheels?)", s):
                expect("gear.mount", "keyed")
            if has("running freely|turn freely|free running|spin freely", s):
                expect("gear.mount", "free")
        if f == "transmission":
            for m in re.finditer(
                r"\b(a|an|one|two|three|four|[0-9]+) (?:keyed |spur |split |retaining |square )*(gear|key|clip|bearing)s?(?: envelopes?)? (?:per|on each|for each|on every) (?:of (?:the )?two )?(?:parallel )?shaft(?:s)?\b",
                s,
            ):
                n = QUANTITIES[m[1]] if m[1] in QUANTITIES else int(m[1])
                expect(m[2] + ".per_shaft", n)
            if has(
                r"(?:both|all|together) (?:on|at) (?:the )?(?:same|one|input|output|first|second) (?:shaft|end)|(?:on|at) (?:one|the same) shaft|one shaft only",
                s,
            ):
                raise Issue("incompatible distribution", p.index, p.quote)
    return tuple(req)


def scalar(f, raw):
    """Fully consume a single field assignment. No inferred length units."""
    s = re.sub(PREFIX, "", raw)
    # A total and a per-side gap are different measurement conventions.
    if (
        "gap" in FIELDS[f]
        and (
            m := re.fullmatch(
                r"(?:(?:common |shared )?(?:bore and keyway )?(?:clearance|gap) (?:of |is )?)?"
                + SIZE
                + r" (?:per side|on each side|each side)(?: (?:of )?clearance)?(?: (?:on|for|at) (?:both )?(?:the )?(?:bores? and (?:the )?keyways?|fit))?",
                s,
            )
        )
        and has("clearance|gap|bore|bores|keyway|keyways", s)
    ):
        v = decimal(Fraction(m[1]) * (20 if m[2] == "cm" else 2))
        return Claim(
            "gap",
            v,
            "per side",
            f"clearance {m[1]} {m[2]} per side for the bore and keyway",
        )
    for k in FIELDS[f]:
        if k not in COUNT:
            continue
        label = "(?:" + COUNT[k] + ")"
        if m := re.fullmatch(label + " " + COPULA + r"([0-9]+)(?: teeth)?", s) or re.fullmatch(
            r"([0-9]+) (?:tooth )?" + label, s
        ):
            if s.endswith(" teeth") and k not in ("driver", "driven"):
                continue
            if "tooth " in s and k not in ("driver", "driven"):
                continue
            return Claim(k, expr(k, m[1]), "count", LABEL[k] + " " + m[1])
    if m := re.fullmatch(r"(.+?) " + COPULA + SIZE, s):
        noun, n, u = m.groups()
    elif m := re.fullmatch(SIZE + r" (?:of )?(.+)", s):
        n, u, noun = m.groups()
    else:
        return None
    k = field_name(f, noun)
    basis = "length"
    if not k and noun.endswith(" radius"):
        k = field_name(f, noun.removesuffix(" radius") + " diameter")
        if k not in {
            "shaft",
            "hub",
            "seat",
            "bore",
            "diameter",
            "foot",
            "waist",
            "mouth",
            "shoulder",
        }:
            return None
        basis = "radius"
    if (
        not k
        and f in ("transmission", "spindle")
        and noun in ("square key", "square keys", "square key width")
    ):
        k = "key"
    if not k:
        return None
    label = "hub axial width" if f == "spindle" and k == "face" else LABEL[k]
    if basis == "radius":
        label = label.replace("diameter", "radius")
    return Claim(
        k,
        decimal(Fraction(n) * (10 if u == "cm" else 1) * (2 if basis == "radius" else 1)),
        basis,
        f"{label} {n} {u}",
    )


def interpret(f, p):
    req = list(scope(f, p))
    text = re.sub(r"\s+", " ", p.quote.lower().replace("’", "'")).strip()
    if re.search(
        r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])|[−≈±<>≠~/%=]|[-+]\s*\d",
        p.quote,
    ):
        raise Issue("unsupported notation", p.index, p.quote)
    if f in ("gears", "transmission"):
        # In a two-gear pair the mate of one labelled gear is the other.
        for role, other in (("driver", "driven"), ("driven", "driver")):
            if pair := re.fullmatch(
                rf"(?:the )?{role}(?: gear)? (?:has|carries) (\d+) teeth and (?:its|the) mate (?:has|carries) (\d+) teeth",
                text,
            ):
                text = f"{role} teeth {pair[1]} and {other} teeth {pair[2]}"
    if f == "transmission":
        if fit := re.fullmatch(
            r"(?:each|every) shaft (?:takes|carries|has|uses) (?:one|a) " + SIZE + r" square key",
            text,
        ):
            req.append(("key.per_shaft", 1))
            text = f"square key side {fit[1]} {fit[2]}"
    if f in ("gears", "transmission"):
        text = re.sub(r"^both (?:gear )?bore diameters\b", "common bore diameter", text)
        if named := re.fullmatch(
            r"(?:both shafts have|each shaft has) (?:an? )?(od|diameter|radius) (?:of )?" + SIZE,
            text,
        ):
            text = f"shaft {named[1]} {named[2]} {named[3]}"
    if edge := parse_edge(f, text):
        k, v, s = edge
        return Clause(s, (Claim(k, v, "dependency", s),), tuple(req))
    # A taper is a joint assertion. Its endpoints are owners, not two
    # interchangeable values with the same unit.
    if f == "vase" and (
        m := re.fullmatch(
            r"(?:(?:vary|taper) )?(?:the )?(?:radial )?wall thickness (?:(?:should |must )?(?:taper|vary) )?from "
            + SIZE
            + r" at (?:the )?(base|floor|bottom|mouth|rim|top) to "
            + SIZE
            + r" at (?:the )?(base|floor|bottom|mouth|rim|top)",
            text,
        )
    ):

        def endpoint(station):
            return "lower" if station in ("floor", "base", "bottom") else "upper"

        k, h = endpoint(m[3]), endpoint(m[6])
        require(k != h)
        text = f"{LABEL[k]} {m[1]} {m[2]} and {LABEL[h]} {m[4]} {m[5]}"
    if f in ("vase", "ornament"):
        text = re.sub(r"\b(?:counter-clockwise|anti-clockwise)\b", "counterclockwise", text)
        text = (
            re.sub(r"\b(?:over|along|across) (?:the )?(?:full|entire) height\b", "", text).strip()
            if ("pattern.extent", "full height") in req
            else text
        )
    # Express per-component distributions via total quantities only after
    # proving both the count and the owner.
    if f == "transmission" and ("gear.per_shaft", 1) in req:
        text = re.sub(
            r"\b(?:one|a) keyed gear on each of (?:the )?two (?:parallel )?shafts\b",
            "two keyed gears on two parallel shafts",
            text,
        )
    if f == "spindle" and re.search(r"\bone[- ]piece hub\b", text):
        text = re.sub(r"\bone[- ]piece hub\b", "hub", text)
        req.append(("hub.body", "one piece"))
    # Whole non-dimensional propositions can be certified against an operation.
    declarations = {
        "gears": (
            (
                r"(?:both (?:gears|wheels) have|each (?:gear|wheel) has) (?:a )?(?:central|concentric|centred|centered) bore",
                "bore.axis",
                "concentric",
                "common gear bores",
            ),
            (
                r"(?:use )?(?:the )?same modules? (?:on|for) (?:the )?(?:both|two) gears",
                "gear.module",
                "shared",
                "common gear module",
            ),
        ),
        "spindle": (
            (
                r"(?:the )?(?:two |both )?(?:journals|bearing seats) (?:must |should )?have (?:equal|identical|the same) diameters?",
                "journal.diameter",
                "shared",
                "two bearing journals",
            ),
        ),
        "transmission": (
            (
                r"(?:the )?(?:two |both )?gears (?:must |should )?be keyed to their shafts",
                "gear.mount",
                "keyed",
                "two keyed gears on two shafts",
            ),
        ),
    }
    for rx, prop, value, s in declarations.get(f, ()):
        if re.fullmatch(rx, text):
            require(PROPERTIES[f][prop] == value)
            return Clause(s, (), tuple(req + [(prop, value)]))
    fields = ()
    # Never keep only a recognized prefix of a coordinated instruction.
    single = scalar(f, text)
    if single:
        fields = (single,)
    else:
        chunks = re.split(r", *(?:and )?| and (?!the keyway\b|keyway\b|keyways\b)", text)
        if 1 < len(chunks) <= len(FIELDS[f]):
            parsed = tuple(scalar(f, c) for c in chunks)
            if all(parsed):
                fields = parsed
    return Clause(" and ".join(x.phrase for x in fields) if fields else text, fields, tuple(req))


def project(f, text):
    original = tuple(segment(text))
    parts = []
    bindings = {}
    for p in original:
        protect(f, p)
        part = interpret(f, p)
        parts.append(part)
        for claim in part.claims:
            k = claim.field
            if k in bindings:
                raise Issue("repeated owner " + k, p.index, p.quote)
            bindings[k] = (expr(k, claim.binding), p.index)
    return original, parts, bindings


def source_for(f, original, parts, bindings):
    source = compile_source("; ".join(row.surface for row in parts), f)
    require(len(source.spans) == len(original))
    source.original = original
    source.spans = tuple(
        replace(p, quote=q.quote) for p, q in zip(original, source.spans, strict=True)
    )
    for k, pair in bindings.items():
        require(source.edges.get(k, pair) == pair)
        source.edges[k] = pair
    for p, part in zip(original, parts, strict=True):
        if p.quote.lower() != part.surface:
            source.events[p.index].append("typed operation clause")
    return source
