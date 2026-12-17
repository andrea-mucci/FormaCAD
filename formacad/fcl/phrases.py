"""Constrain readings by the semantics of whole dimension phrases.

Rewrites are scoped to one family, never erase arbitrary unknown words and
retain a reversible index for every numeric citation. The caller still has
to prove every clause and construct exactly one graph."""

import re
from dataclasses import dataclass, replace

from .evidence_check import decimal, marks
from .ground import segment
from .obligations import Issue
from .spec import FIELDS, TERM, require
from .witness import has

Q = r"\d+(?:\.\d+)?\s*(?:mm|cm)"

RULES = {
    "gears transmission": (
        (
            "mesh",
            r"meshing (?:external )?(?=(?:spur )?(?:gears?|wheels?)\b)",
            "external ",
        ),
        (
            "distinct shafts",
            r"keyed (?:to|on) (?:separate|individual|distinct) shafts",
            "keyed to two shafts",
        ),
        ("one to one", r"each keyed (?:to|on) its own shaft", "keyed to two shafts"),
    ),
    "gears": (
        (
            "shared bore",
            r"(bore (?:radius|diameter) (?:is )?" + Q + r") on each (?:wheel|gear)",
            r"common \1",
        ),
        (
            "shared bore",
            r"on each (?:wheel|gear)(?=,? (?:use |set |the )?(?:a )?bore (?:radius|diameter))",
            "for both gears",
        ),
        (
            "shared diameter",
            r"both shafts have the same diameter(?= which i still need to specify)",
            "common shaft diameter",
        ),
        ("free pair", r"^both run freely$", "both gears turn freely"),
    ),
    "spindle": (
        (
            "support",
            r"support (?:the )?shaft (?:on|at|with) (two|2) bearings",
            r"shaft with \1 bearings",
        ),
        (
            "hub mounting",
            r"(spindle|shaft) carrying (?=(?:a |one |single )?(?:keyed )?hub\b)",
            r"\1 with ",
        ),
        (
            "journal assembly",
            r"an? (annular )?bearing envelope at each end(?: of the (?:shaft|spindle))?$",
            r"two \1bearing envelopes",
        ),
        (
            "axial placement",
            r"^on (?:a |the )?(keyed )?spindle put (?:a |one )(?:single )?hub between two (annular )?bearing envelopes$",
            r"\1spindle with one hub between two \2bearing envelopes",
        ),
        (
            "hub OD",
            r"(?<=hub axial width )([^,]*\b(?:below|above|than) )its outside diameter",
            r"\1hub outside diameter",
        ),
    ),
    "transmission spindle": (
        (
            "fit",
            r"on each side (?=for (?:both )?(?:the )?bores? and (?:the )?keyways?)",
            "per side ",
        ),
        (
            "fit",
            r"(per side|each side) (?=for (?:both )?(?:the )?bores? and (?:the )?keyways?)",
            r"\1 clearance ",
        ),
    ),
    "vase ornament": (
        ("wall reference", r"(upper|lower) one(?= on edits$)", r"\1 wall"),
        (
            "profile",
            r"(mean|nominal) exterior (?=dimensions|diameters|profile)",
            r"\1 outside ",
        ),
        (
            "profile",
            r"(outside|outer) (dimensions|diameters) (?:taken |measured )?(?:before|excluding) (?:the )?relief",
            r"\1 \2 before relief",
        ),
        (
            "profile",
            r"^measure each (outside|outer) diameter before (?:adding )?relief$",
            r"\1 diameters before relief",
        ),
        ("height", r"standing (?=" + Q + r" (?:high|tall)\b)", "with height "),
    ),
    "ornament": (
        (
            "radial increment",
            r"extra (?=(?:" + Q + r" (?:of )?)?radial (?:bulge|swell)\b)",
            "",
        ),
        (
            "radial increment",
            r"(?:add ("
            + Q
            + r") to (?:the )?radius|(?:use )?("
            + Q
            + r") extra radius) at mid[ -]height",
            r"radial swell \1\2 at mid height",
        ),
    ),
    "plate": (
        (
            "depth relative to thickness",
            r"^((?:pocket |recess )?depth (?:is )?"
            + Q
            + r") below ((?:the )?(?:plate |stock )?thickness)$",
            r"\1 less than \2",
        ),
        (
            "cut subject",
            r"^cut (?=(?:one |a )?(?:centred |centered |round |circular |blind )+pocket\b)",
            "mill ",
        ),
        (
            "cut result",
            r"^pocket (?:the )?top centrally,? making (?=(?:a |one )(?:single |blind |circular |round )+(?:recess|pocket)\b)",
            "top central ",
        ),
        (
            "depth",
            r"^stop (?=" + Q + r" down from (?:the )?top(?: surface| face)?$)",
            "cut ",
        ),
        (
            "constant web",
            r"(under (?:the )?(?:pocket|recess)) regardless of (?:the )?(?:plate |stock )?thickness",
            r"\1",
        ),
        (
            "web datum",
            r"^leave ("
            + Q
            + r") between (?:its|the pocket's) bottom and the underside(?: if we change (?:the )?(?:plate |stock )?thickness)?$",
            r"leave \1 of stock under the pocket",
        ),
    ),
}

ROLES = {
    "shaft": r"(?:main |common )?shaft (?:diameter|od)",
    "bore": r"(?:common )?bore diameter",
    "hub": r"hub (?:outside diameter|od)",
    "seat": r"(?:journal|bearing seat) diameter",
    "face": r"(?:gear )?face width|(?:hub |its )?axial width",
    "gap": r"(?:(?:common|total|diametral|bore and keyway) )+clearance",
    "backlash": r"(?:total )?(?:circular )?backlash",
    "key": r"(?:square )?key (?:size|side)",
    "depth": r"(?:pocket |recess )?depth",
    "diameter": r"(?:pocket|recess) diameter",
    "floor": r"floor(?: thickness)?",
    "wall": r"(?:radial )?wall(?: thickness)?",
    "lower": r"lower (?:radial )?wall(?: thickness)?",
    "upper": r"upper (?:radial )?wall(?: thickness)?",
    "amplitude": r"(?:radial )?amplitude",
    "relief": r"(?:radial )?relief",
    **{k: rf"(?:plate |stock )?{k}" for k in ("length", "width", "thickness")},
    **{k: rf"(?:outside )?{k} (?:od|diameter)" for k in ("foot", "waist", "mouth", "shoulder")},
}

DIRECT = r"(?:is |should |must |to |always |at |be |stay |equal to |follow |follows |track |tracks |from |tied to |linked to )*"

INCREASE = r"above|(?:more|larger|thicker|greater|wider|longer) than"

DECREASE = r"below|(?:less|smaller|thinner|narrower|shorter) than"


def infer_edges(f, p):
    """Compile complete, unambiguous equation fragments without consulting drafts."""
    if f == "spindle":
        face = r"(?:hub |its )?axial width"
    else:
        face = r"(?:gear )?face width"
    patterns = ROLES | {"face": face}
    fields = [k for k in FIELDS[f] if k in patterns]
    name = "(?:" + "|".join(patterns[k] for k in fields) + ")"
    target = "(?:the |that )?(" + name + ")"
    operator = rf"({INCREASE}|{DECREASE}|plus)"

    def role(s):
        (k,) = [k for k in fields if re.fullmatch(patterns[k], s)]
        return k

    for part in re.split(r", |\band (?!(?:the )?keyway\b)", p.quote.lower().replace("-", " ")):
        s = re.sub(
            r"^(?:(?:please|always|set|keep|make|use|hold|tie|have|let|drive|give|each) )+",
            "",
            part.strip(),
        )
        lhs = target + " " + DIRECT
        if m := re.fullmatch(
            lhs + r"(twice|half|double|equal to|the same as|matches?|follows?) (?:of )?" + target,
            s,
        ):
            child, op, parent = m.groups()
            yield (
                role(child),
                role(parent) + ({"twice": "*2", "double": "*2", "half": "/2"}.get(op, "")),
            )
            continue
        if m := re.fullmatch(lhs + rf"({Q}) " + operator + " " + target, s):
            child, n, op, parent = m.groups()
        elif m := re.fullmatch(lhs + target + rf" (plus|minus) ({Q})", s):
            child, parent, op, n = m.groups()
        elif m := re.fullmatch(
            target + " (?:must |should |always )*exceeds? " + target + rf" by ({Q})", s
        ):
            child, parent, n = m.groups()
            op = "plus"
        else:
            continue
        (number,) = marks(n)
        mm = number.amount * (10 if number.unit == "cm" else 1)
        sign = "+" if re.fullmatch(INCREASE + "|plus", op) else "-"
        yield role(child), role(parent) + sign + decimal(mm)


def protect(f, p):
    s = re.sub(r"[\s-]+", " ", p.quote.lower())
    if has(
        r"except|other than|not both|but not|omitting|omit|rather than|excluding (?!relief)|asymmetric|independently|separately|just one|no (?!decision)|reversed?|opposite direction",
        s,
    ):
        raise Issue("exception or polarity", p.index, p.quote)
    if re.search(r"\b" + Q + r" (?:minus|subtract(?:ed from)?)\b", s):
        raise Issue("reversed difference", p.index, p.quote)
    if has(
        r"more than one|at least|at most|one of the two|except for|one end only|one end alone|plus another|only on|in place of|instead of|just one|one instead|together with another|one extra|plus one more|omit|not on|not in|not from|not for|not the|not a|do not|leave out",
        s,
    ):
        raise Issue("unsupported exclusion or count", p.index, p.quote)
    if f in ("vase", "ornament"):
        bad = r"(?:rim|mouth|top) (?:back )?(?:to|toward|down to) (?:the )?(?:base|bottom|foot|floor)|(?:including|with|after|over|across) (?:the )?(?:raised )?(?:fluting|flutes|ribbing|ribs|relief|peaks|crests) (?:included|added|in diameter)|(?:diameters?|profile|dimensions?) (?:measured )?(?:after|with|including|over|across) (?:the )?(?:ribs?|flutes?|relief|decoration)|from underneath|looking up|from inside|wall diameter|diametral wall|axial (?:floor )?wall|inward|(?<!counter )clockwise|cw"

    elif f == "plate":
        bad = r"(?:from|on|in|into|through) (?:its |the )?(?:underside|back|sides?|edges?|base|bottom|lower|end)|(?:pocket|recess) (?:at|on|near) (?:the )?(?:end|edge|corner)|(?:off|not) (?:centre|center)|(?:square|rectangular) (?:blind |central |centred |centered )*(?:cut|pocket|recess)|(?:top|upper) (?:and|or) (?:the )?(?:lower|bottom)"
    else:
        bad = r"(?:radial|axial|per side|one sided) (?:circular |total )?backlash|backlash (?:is )?(?:radial|axial|on each|per)|(?:keyway|shaft|journal|hub) (?:axial |overall )?length|gear (?:root|pitch|outside) diameter|(?:driven|driver|input|output) (?:gear |wheel )?(?:only|alone)|only (?:the )?(?:input|output|driven|driver)|(?:one|single) (?:shared|common) shaft|(?:round|circular|rectangular) keys?|bore (?:of|in|through) (?:each |both |the )?(?:shaft|hub and shaft)|clearance (?:at|along) (?:the )?ends?"
    if has(bad, s):
        raise Issue("unsupported reference or basis", p.index, p.quote)


@dataclass
class Source:
    original: tuple
    spans: tuple
    events: dict
    edges: dict

    @property
    def text(self):
        return "; ".join(p.quote for p in self.spans)

    def locate(self, k, e):
        """Return the raw text and absolute offsets, even for an expanded phrase."""
        i = e["sentence"] - 1
        src, view = self.original[i], self.spans[i]
        out = dict(e, clause=src.quote)
        if "offset" in e:
            norm = [m for m in marks(view.quote.lower()) if m.raw[0].isdigit()]
            raw = [m for m in marks(src.quote.lower()) if m.raw[0].isdigit()]
            require([m.raw for m in norm] == [m.raw for m in raw])
            if view.quote == src.quote:
                pos = e["offset"]
            else:
                (pos,) = [b.pos for a, b in zip(norm, raw, strict=True) if a.pos == e["offset"]]
            out.update(offset=pos, absolute=src.start + pos)
        if self.events[src.index]:
            out["interpretation"] = self.events[src.index]
        return out

    def enforce(self, plan):
        for k, (b, i) in self.edges.items():
            if plan.factmap().get(k) != b or plan.sources().get(k) != i:
                raise Issue("unproved directional relation", i, self.original[i - 1].quote)


def compile_source(text, f):
    originals = tuple(segment(text))
    spans = []
    events = {}
    edges = {}
    cut_declared = False
    for p in originals:
        protect(f, p)
        if f == "plate":
            mention = p.quote.lower().replace("-", " ")
            new = list(
                re.finditer(
                    r"\b(?:cut|make|mill|machine|making|add|give it|with|form) (?:one|a) (?:centred |centered |round |single |circular |central |blind |top )*(?:pocket|recess)\b(?! (?:depth|radius|diameter))",
                    mention,
                )
            )
            if len(new) > 1 or (new and cut_declared):
                raise Issue("additional cut", p.index, p.quote)
            cut_declared |= bool(
                new
                or has(
                    r"(?:blind|circular|round|central|centred|centered) (?:pocket|recess)|pocket the top",
                    mention,
                )
            )

        s = p.quote.replace("’", "'")
        tags = []
        rules = [rule for group, r in RULES.items() if f in group.split() for rule in r]
        if has("between|weighing|undecided|choos[a-z]*|or|options", s.lower()):
            rules.extend(
                (
                    ("uncertainty", r"might choose (?=" + Q + r" or )", "choose "),
                    ("choice", r"(?<=mm) against (?=" + Q + r"\b)", " versus "),
                    ("choice", r"(?<=cm) against (?=" + Q + r"\b)", " versus "),
                    (
                        "choice",
                        r" and i haven't picked one yet$",
                        " and i am undecided",
                    ),
                    ("choice", r" once i confirm$", ""),
                )
            )
        rules.extend(
            (
                ("pending", r"(?:still )?to be specified$", "unspecified"),
                (
                    "pending",
                    r"i still need to choose (?=that (?:clearance|diameter|width)\b)",
                    "undecided ",
                ),
                ("context", r"^(?:show|draw) me (?:a |an )?", "design a "),
            )
        )
        for tag, pattern, repl in rules:
            after = re.sub(
                (r"(?<![a-zA-Z])" if not pattern.startswith((" ", "(?<=")) else "")
                + "(?:"
                + pattern
                + r")",
                repl,
                s,
                flags=re.I,
            )
            if after != s:
                tags.append(tag)
                s = after
        # Only a complete, supported assembly clause can discharge an
        # imperative. Never strip an imperative before arbitrary objects.
        if f in ("transmission", "spindle") and not re.search(r"\d", s):
            s2 = re.sub(
                r"^(?:(?:the |a )?(?:keyed )?spindle )?(?:must have|include) (?=(?:the )?(?:two )?(?:annular )?bearing envelopes and (?:one hub|split retaining clips)$)",
                "with ",
                s,
                flags=re.I,
            )
            if s2 != s:
                if has("spindle", s.lower()):
                    s2 = "keyed spindle " + s2 if has("keyed", s.lower()) else "spindle " + s2
                tags.append("component requirement")
                s = s2
        if (
            f == "plate"
            and has("pocket|recess", s.lower())
            and re.search(
                r"^give it (?:a |one )(?:blind |round |central |centred |centered |circular )+(?:recess|pocket)\b",
                s,
                re.I,
            )
        ):
            s = re.sub(r"^give it ", "with ", s, flags=re.I)
            tags.append("cut declaration")
        if tags and re.search(
            r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])|[−≈±<>≠~/%=]|[-+]\s*\d",
            p.quote,
        ):
            raise Issue("invalid notation", p.index, p.quote)
        require(len(segment(s)) == 1)
        view = replace(p, quote=s)
        spans.append(view)
        events[p.index] = tags
        for k, b in infer_edges(f, view):
            require(k not in edges and TERM.fullmatch(b))
            edges[k] = (b, p.index)
    return Source(originals, tuple(spans), events, edges)
