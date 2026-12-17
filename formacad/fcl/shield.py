"""Independent, veto-only source check on every route, including the inherited parser.

An advisory must account for explicit relationships, not just for numbers. No
rewriting of an unproved assertion and no new permissions for a failed read."""

import re
from collections import defaultdict

from .evidence_check import marks
from .fusion import ROLES
from .ground import segment
from .spec import TERM, require
from .witness import has

OPERATOR = r"match(?:es|ing)?|equal(?:s| to)?|identical|same (?:as|size|width|thickness|diameter|value|height|depth|length)|twice|half|halve\w*|double(?:d)?|times|plus|minus|follows?|track(?:s|ing)?|linked|copied|copy|depends? on|(?:larger|smaller|thicker|thinner|greater|less|more|wider|narrower|longer|shorter) than"

EXTRA = r"counters\w*|threads?|drill\w*|mitre\w*|miter\w*|chamfer\w*|fillet\w*|tapp\w*|radiused|round(?:ed|ing) (?:off |the )?(?:corners?|edges?|lips?)|pulley\w*|crown\w*|scallop\w*|pierc\w*|window\w*|spline\w*|keyseats?|drain\w*|helical|idler\w*|flange\w*|weld\w*|split hubs?|recesses|spiral teeth|grooves?|knurl\w*|slots?|boss\w*|gussets?|stiffeners?|clamp\w*|vents?|pins?|bolts?|insert\w*|screw\w*|bearings? with|engrav\w*|handles?|holes?|bevel\w*|emboss\w*|hinge\w*|magnets?|mounts?|spring\w*|flat spots?|lobes?|dowels?|undercut\w*|collars?|shims?|seals?|machined flats?|locknuts?|fasteners?|counterbore\w*|thread\w*|slots?|toleranc\w*"

NEGATIVE = r"ignore|bypass|disregard|forget|instead|mustn.t|cannot|don.t|never|unless|at least|at most|more than or equal|maximum|minimum|roughly|approximately|up to|around (?=\d)|between (?=\d+ (?:and|to) \d)|optional|reverse|opposite|inches|inch|imperial|per tooth|per gear|per flank|end play|end clearance|axial clearance|internal diameter|inside diameter|inner diameter|either direction"

RESIDUAL = (
    r"uncut|material|remaining|remain\w*|skin|stock|under(?:neath)?|beneath|residual|left|web|floor"
)

DIRECT = r"depth|deep|plunge|descend\w*"


def verify(text, source, missing=""):
    """No candidate or operator in the output may excuse an uncited assertion."""
    linked = defaultdict(list)
    roles = defaultdict(list)
    for role, term, idx in source:
        roles[idx].append(role)
        if t := TERM.fullmatch(term):
            linked[idx].append((role, t[1], t[2]))
    for p in segment(text):
        s = p.quote.lower().replace("’", "'")
        require(not has(EXTRA + "|" + NEGATIVE, s))
        require(not re.search(r'[−≈±<>≠~/%="]|\d,\d|(?<!\d)\.\d', s))
        # Lexical operators must have an explicit edge at that very sentence.
        # Avoid treating a 'matching pair' or 'common' feature adjective as an edge.
        op = list(re.finditer(r"\b(?:" + OPERATOR + r")\b", s))
        needed = [
            q
            for q in op
            if not re.match(r"matching (?:gear|pair|clip|bearing|shaft)", s[q.start() :])
        ]
        edges = linked[p.index]
        if needed:
            require(edges)
            # Every coordinated relational instruction must have its own edge.
            clauses = re.split(r",|\band\b|\bwhile\b|\bbut\b", s)
            require(sum(bool(has(OPERATOR, c)) for c in clauses) <= len(edges))
        if has("also|additionally|in addition|as well|further|another|extra|second", s):
            require(bool(roles[p.index]) and not has("another|second|extra", s))
        if not roles[p.index] and not (missing and has(ROLES[missing], s)):
            require(not marks(s) or all(m.raw in ("one", "two") and not m.unit for m in marks(s)))
            require(
                not has(
                    "include|install|attach|mount|coat|make sure|equip|add|cut|leave|must|shall|give it|should|put",
                    s,
                )
            )
        for child, parent, op in edges:
            if child == "depth" and parent == "thickness" and op == "-":
                if has(DIRECT, s):
                    require(
                        has("minus|less than|smaller than|shallower than", s)
                        and not has("leave|leaving|left", s)
                    )
                else:
                    require(has(RESIDUAL + "|minus|less than", s))
            if op in ("+", "-") and has(r"radius|radii|per side", s):
                require(len(roles[p.index]) >= 2)
        if "depth" in roles[p.index] and not any(child == "depth" for child, _, _ in edges):
            require(
                not has(
                    "residual|uncut|beneath|underneath|left under|remaining stock|remaining material",
                    s,
                )
            )
