"""Find a unique, fully checkable pair and isolate unresolved literal owners.

All substitutions are private hypotheses for the frozen dimensional solver.
A normalized span is never a citation and cannot be returned as evidence.
"""

import re
from dataclasses import dataclass, replace
from itertools import combinations, product

from . import clause_map, map_review, pair_clauses, pair_evidence, partial, transmission
from .decision import FAIL
from .drive_evidence import Member, _normal
from .ground import segment
from .spec import NUM, literal, require

# Neutral framing words can extend a title, never a declaration or a mesh.
# Retain the old inventory checks on the remaining words.
_CONTEXT = re.compile(
    r"\b(?:brief|job|project|exercise|assignment|request|example|sample|training|"
    r"educational|classroom|teaching|lab|laboratory|tabletop|desktop|practice|"
    r"demo|shop|shopfloor|modeling|modelling|mockup|small|compact|simple|basic|"
    r"new|propose|proposing|specify|specifying|drawn|setup|shown|build|"
    r"require|requires|want|need|looking|draw|provide|please|particular)\b",
    re.I,
)
_ID = re.compile(r"\b[A-Z][A-Za-z0-9_]{0,31}\b")
_COUNT = re.compile(r"\b[1-9][0-9]{0,5}\b")


def _member(s):
    if not map_review._TOOTH.search(s.quote):
        return
    raw = _normal(s.quote)
    counts = _COUNT.findall(raw)
    if len(counts) != 1:
        return
    require(not transmission.veto(raw) and not re.search(r"\bpinion\b", raw, re.I))
    exact = pair_clauses.declaration(raw)
    if exact:
        name = exact.split()[1]
    else:
        possible = [n for n in _ID.findall(raw) if n.lower() not in map_review._DECL]
        if len(possible) != 1:
            return
        (name,) = possible
    return Member(name, counts[0], s.index), replace(s, quote=exact or raw)


def _screen(spans, scope, members, mesh):
    """Reuse the original screen or a complete, anchored structural parse."""
    pattern = re.compile(r"\b(?:" + "|".join(m.name for m in members) + r")\b")
    header, edge = spans[scope - 1], spans[mesh - 1]
    title = _normal(header.quote)
    require(not pattern.search(title) and re.search(r"\btransmission\b", title, re.I))
    require(
        not re.search(
            r"\b(?:and|plus) (?:an? |one |two )?(?:keyed |spur |external )*(?:gears?|wheels?|members?|pairs?|stages?)\b",
            title,
            re.I,
        )
    )
    require(len(re.findall(r"\bstages?\b", title, re.I)) <= 1)
    if pair_clauses._HEADING.fullmatch(title):
        title = "Transmission"
    else:
        title = " ".join(_CONTEXT.sub("", title).split())
    candidate = spans.copy()
    candidate[scope - 1] = replace(header, quote=title)
    try:
        pair_evidence._candidate(_normal(edge.quote), pattern)
        require(map_review._CONTACT.search(edge.quote))
        candidate[mesh - 1] = replace(edge, quote="The two gears mesh")
    except FAIL:
        pass
    map_review._witnesses(candidate, scope, members, mesh)
    return candidate


def _structure(spans):
    require(9 <= len(spans) <= 10)
    declarations = [m for s in spans if (m := _member(s))]
    titles = [s.index for s in spans if map_review._HEADING.search(s.quote)]
    edges = [s.index for s in spans if map_review._CONTACT.search(s.quote)]
    found = []
    for (a, first), (b, second) in combinations(declarations, 2):
        if a.name.lower() == b.name.lower() or a.count == b.count:
            continue
        structured = spans.copy()
        structured[a.sentence - 1], structured[b.sentence - 1] = first, second
        for scope, mesh in product(titles, edges):
            core = scope, (a, b), mesh
            if len({scope, mesh, a.sentence, b.sentence}) != 4:
                continue
            try:
                checked = _screen(structured, *core)
            except FAIL:
                continue
            found.append((core, checked))
            require(len(found) == 1)
    (result,) = found
    return result


# A quantity *proposal* needs an intact positive number in mm, a unique
# axis and no other intent. An unrecognised relation must never turn into
# a literal. Do not remove arbitrary words to make a phrase parse.
_NUMBER = re.compile(rf"(?<![\w.])({NUM})\s*mm\b")
_GLUE = set(
    """
a an the to of for both each every these them this on at in along
through throughout between across per with common same shared matching
please we i need needs want would like set choose specify give make allow use
put leave keep take machine cut provide size require adopt call calls shall
should must will is are be have has measure measures measuring get gets as
""".split()
)
_LABELS = {
    "module": ("module", "gear gears wheel wheels tooth teeth mesh"),
    "face": ("face width", "gear gears wheel wheels face faces width widths wide axial"),
    "shaft": ("shaft diameter", "shaft shafts keyed diameter diameters od round dia"),
    "key": ("key width", "key keys square width widths wide across shaft shafts"),
    "backlash": ("backlash", "gear gears tooth teeth mesh meshing pitch circle tangential"),
    "gap": (
        "clearance",
        "gap clearance fit fits running shaft shafts bore bores gear gears key keys keyway "
        "keyways total overall diametral diametrical radial per side diameter widths width",
    ),
}
_ANCHORS = {
    "module": r"module",
    "shaft": r"shafts?",
    "key": r"keys?",
    "face": r"faces?",
    "backlash": r"backlash",
    "gap": r"clearance|gap",
}
_TOTAL = {"total", "overall", "diametral", "diametrical"}


@dataclass(frozen=True)
class Application:
    field: str
    amount: str
    basis: str
    sentence: int

    def normalized(self):
        prefix = {"total": "total ", "per_side": "per side "}.get(self.basis, "")
        return f"{prefix}{_LABELS[self.field][0]} {self.amount} mm"

    def question(self, spans):
        target = partial._MEASURES[self.field]
        if self.field == "gap":
            target = "clearance for both the shaft-to-bore diameter and the keyway width"
        basis = {
            "nominal": "",
            "unspecified": " The total or per-side convention remains open.",
            "total": " The quoted value is the total.",
            "per_side": " The quoted value is per side.",
        }[self.basis]
        return dict(
            field=self.field,
            kind="application",
            unit="mm",
            sentence=self.sentence,
            clause=vars(spans[self.sentence - 1]).copy(),
            amount=self.amount,
            basis=self.basis,
            options=["both_fits" if self.field == "gap" else "apply", "revise"],
            prompt=(
                f"Does sentence {self.sentence} specify {self.amount} mm as the {target}?"
                f"{basis} If it applies elsewhere or includes any other requirement, choose revise."
            ),
        )


def _application(span):
    raw = _normal(span.quote)
    require(not transmission.veto(raw))
    (hit,) = _NUMBER.finditer(raw)
    rest = (raw[: hit.start()] + " " + raw[hit.end() :]).lower()
    require(
        re.fullmatch(
            r"[a-zA-Z ,:=]+",
            rest.replace("shaft-to-bore", "shaft to bore").replace("per-side", "per side"),
        )
    )
    words = re.findall("[a-z]+", rest)
    require(len(words) <= 26)
    require("per" not in words or "side" in words)
    choices = []
    for axis, anchor in _ANCHORS.items():
        labels = set(_LABELS[axis][1].split()) | {axis}
        if set(words) <= labels | _GLUE and sum(bool(re.fullmatch(anchor, w)) for w in words) == 1:
            choices.append(axis)
    (field,) = choices
    if field in ("key", "face"):
        require(any(w in {"width", "widths", "wide", "across"} for w in words))
    if field == "shaft":
        require(any(w in {"diameter", "diameters", "od", "dia"} for w in words))
    basis = "nominal"
    if field == "gap":
        total = [w for w in words if w in _TOTAL]
        if _DIAMETER.search(rest):
            total.append("diameter")
        side = transmission._SIDE.findall(rest)
        require(len(total) + len(side) <= 1)
        require("side" not in words or side)
        require("per" not in words or "per side" in rest or "per-side" in rest)
        basis = "total" if total else "per_side" if side else "unspecified"
    return Application(field, literal(hit[1]), basis, span.index)


_DIAMETER = re.compile(r"\b(?:on|across|in) (?:the )?diameter\b")


def fit_questions(spans):
    """Distinguish a shared fit, an incomplete scope and an unrelated gap.

    Run before both the original and the extended binder. Neither can
    silently extend a single fit or reinterpret a mesh gap as a bore gap.
    """
    required = set()
    for span in spans:
        raw = span.quote.lower()
        if not transmission._FIT.search(raw):
            continue
        words = set(re.findall("[a-z]+", raw))
        bore = bool(words & {"shaft", "shafts", "bore", "bores"})
        key = bool(words & {"key", "keys", "keyway", "keyways"})
        if words & {"gear", "gears", "wheels", "wheel", "teeth", "mesh"}:
            require(bool(words & {"bore", "bores"}) and "between the gears" not in raw)
        if _DIAMETER.search(raw):
            require(not transmission._SIDE.search(raw))
            required.add(span.index)
        if bore != key:
            required.add(span.index)
    return required


def _unresolved(span, before):
    # Already supported facts and full expression frames take priority.
    if any(r.get("sentence") == span.index and "suggestion" in r for r in before["fields"]):
        return
    try:
        candidate = replace(span, quote=pair_evidence._quantity(span))
        facts, pair = transmission.read(candidate)
        if facts and not pair:
            return
    except FAIL:
        pass
    try:
        return _application(span)
    except FAIL:
        return


def recover(text, prior, before, *, clarify):
    spans = segment(text)
    core, normalized = _structure(spans)
    scope, members, mesh = core
    # Substitution must never hide an owner. Check the original spans too,
    # even when an identifier happens to be a word in the axis vocabulary.
    names = re.compile(r"\b(?:" + "|".join(m.name for m in members) + r")\b")
    structural = {scope, mesh, *(m.sentence for m in members)}
    require(not any(names.search(s.quote) for s in spans if s.index not in structural))
    required = fit_questions(spans)
    applications = []
    for span in spans:
        if span.index not in required:
            continue
        app = _application(span)
        require(clarify and app.field == "gap")
        applications.append(app)
        normalized[span.index - 1] = replace(span, quote=app.normalized())
    try:
        claim, plan = map_review._bind(normalized, text, prior, *core)
    except FAIL:
        require(clarify)
        for span in spans:
            if span.index in structural or span.index in required:
                continue
            if app := _unresolved(span, before):
                applications.append(app)
                normalized[span.index - 1] = replace(span, quote=app.normalized())
        require(len(required) < len(applications) <= 2)
        claim, plan = map_review._bind(normalized, text, prior, *core)
    require(len(applications) <= 2)
    for app in applications:
        require(claim.dimensions[clause_map.AXES.index(app.field)] == app.sentence)
        facts = [*plan.facts, *(c.alternatives[0][0] for c in plan.choices[1:])]
        (fact,) = [f for f in facts if f.field == app.field]
        require(fact.term == app.amount)
        if app.basis == "unspecified":
            require(any(c.field == app.field for c in plan.choices))
        else:
            require(fact.basis == app.basis)
    plan.book.spans = spans
    return (
        claim,
        plan,
        [app.question(spans) for app in sorted(applications, key=lambda a: a.sentence)],
    )
