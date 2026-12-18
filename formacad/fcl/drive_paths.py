"""Directed evidence for the two named gears in a keyed transmission.

Recognize complete clauses, including attachment to a labelled shaft. A shaft
label by itself, proximity, meshing, and gear size never establish an edge.
Original spans are authoritative. Rewrites are internal to the proof checker.
"""

import re
from dataclasses import replace

from . import component_proposals as previous
from . import drive_evidence as evidence
from . import transmission
from .decision import FAIL
from .ground import segment
from .spec import require
from .transmission import ROLES

_GEAR = evidence._ENTITY
_PORT = r"(?:the )?(input|output|driving|driven|driver|follower)(?:[- ]side)? shaft"
_MOUNT = (
    r"(?:on|onto|to|(?:is |must be |shall be |will be )?(?:mounted|keyed|fixed|secured|attached|fitted|coupled|connected) (?:on|onto|to)|"
    r"is on|sits on|mounts on|goes on|belongs on|rides on|is carried by)"
)
_MOUNTS = (
    re.compile(rf"{_GEAR} {_MOUNT} {_PORT}"),
    re.compile(
        rf"(?:mount|key|fit|fix|attach|secure|put|place|install|connect|couple) {_GEAR} (?:on|to|onto) {_PORT}"
    ),
    re.compile(rf"{_PORT} (?:carries|takes|holds|supports|is fitted with|is keyed to) {_GEAR}"),
    re.compile(rf"(?:on|onto) {_PORT},? (?:mount|key|fit|put|place|install) {_GEAR}"),
)
_ROLE = (
    r"(input|driving|driver|output|driven|follower)(?:[- ](?:spur )?(?:gear|wheel|member|side))?"
)
_DESIGNATIONS = (
    re.compile(
        rf"{_GEAR} (?:is|as|acts as|serves as|shall be|will be|must be|is to be) (?:the )?{_ROLE}"
    ),
    re.compile(rf"(?:the )?{_ROLE}(?: is|:| shall be| will be| must be) {_GEAR}"),
    re.compile(
        rf"(?:select|choose|set|use|make|designate|assign|treat|take|let) {_GEAR} (?:as |be )?(?:the )?{_ROLE}"
    ),
)
_SOURCE = r"(?:the |a )?(?:motor|prime mover|input shaft)"
_SINK = r"(?:the |a )?(?:load|output shaft)"
_ACTION = r"(?:drives|turns|rotates|powers)"
_MEDIA = r"(?:power|motion|torque|rotation|drive)"
_SEND = rf"(?:passes|transmits|sends|feeds|transfers|supplies|delivers|provides) (?:the |its )?{_MEDIA} to"
_RECEIVE = rf"(?:takes|gets|receives|draws|accepts|obtains) (?:all )?(?:the |its )?{_MEDIA} from"
_INPUT = re.compile(
    rf"(?:{_SOURCE} (?:{_ACTION}|{_SEND}) {_GEAR}|"
    rf"{_GEAR} (?:is (?:turned|powered|driven|rotated) by|{_RECEIVE}) {_SOURCE})"
)
_OUTPUT = re.compile(
    rf"(?:{_GEAR} (?:{_ACTION}|{_SEND}) {_SINK}|"
    rf"{_SINK} (?:is (?:turned|powered|driven|rotated) by|{_RECEIVE}) {_GEAR})"
)
_FORWARD = re.compile(
    rf"(?:(?:run|set up|arrange|configure|build|design) (?:the )?(?:transmission|pair) with {_GEAR} driving {_GEAR}|"
    rf"{_GEAR} (?:is driving|imparts (?:the )?{_MEDIA} to|{_SEND}) {_GEAR}|"
    rf"(?:let|have|make) {_GEAR} (?:drive|turn|rotate|power) {_GEAR}|"
    rf"(?:the )?{_MEDIA} (?:flows|travels|moves|goes|is passed|is sent|is delivered) from {_GEAR} (?:to|into) {_GEAR}|"
    rf"{_SOURCE} {_ACTION} {_GEAR},? which {_ACTION} {_GEAR}(?: through the mesh)?)"
)
_REVERSE = re.compile(
    rf"(?:{_GEAR} (?:is (?:driven|powered) from|{_RECEIVE}) {_GEAR}|(?:drive|turn|rotate|power) {_GEAR} (?:with|using|by) {_GEAR}|"
    rf"(?:the )?{_MEDIA} (?:is )?(?:fed|supplied|sent|delivered|transmitted|transferred) to {_GEAR} (?:from|by) {_GEAR})"
)
_HEADER = re.compile(
    r"(?:(?:please )?(?:lay out|set up|prepare|make|build|model|design|create|draw|specify|"
    r"(?:i|we) (?:need|want)) )?(?:a model of )?(?:a |the |this )?"
    r"(?:(?:single[- ]stage|two[- ](?:wheel|gear)|keyed|spur|external|gear|geared) ){0,5}"
    r"transmission(?: (?:with|using) (?:a pair of |two )?(?:keyed |external |spur ){0,3}gears)?",
    re.I,
)


def _endpoint(frame):
    for kind, patterns in (("shaft", _MOUNTS), ("role", _DESIGNATIONS)):
        for pattern in patterns:
            if match := pattern.fullmatch(frame):
                return ("driver" if match[1] in ("input", "driver", "driving") else "driven"), kind
    if _INPUT.fullmatch(frame):
        return "driver", "source"
    if _OUTPUT.fullmatch(frame):
        return "driven", "load"
    raise ValueError("unverified connection")


def _connections(quote, pattern):
    """Return one or two independently checkable port bindings."""
    text = evidence._normal(quote)
    names = pattern.findall(text)
    require(1 <= len(names) <= 2 and len(set(names)) == len(names))
    frame = pattern.sub("@", text).lower().removeprefix("please ")
    if len(names) == 2:
        for predicate, reverse in ((_FORWARD, False), (_REVERSE, True)):
            if predicate.fullmatch(frame):
                return list(
                    zip(
                        ROLES,
                        names[::-1] if reverse else names,
                        ("flow", "flow"),
                        strict=True,
                    )
                )
    try:
        direct = evidence._direction(text, pattern)
        return [(role, name, "direct") for role, name in direct.items()]
    except ValueError:
        pass
    parts = re.split(r",? (?:and|while|whereas) |, ", frame) if len(names) == 2 else [frame]
    require(len(parts) == len(names) and all(part.count("@") == 1 for part in parts))
    # A shared imperative can introduce both bindings. Do not elide an
    # actual predicate, a negation or an alternative on the second member.
    if len(parts) == 2 and (
        verb := re.match(r"(make|use|designate|assign|mount|key|fit|put|place|install) ", parts[0])
    ):
        if re.fullmatch(rf"{_GEAR} (?:as )?(?:the )?{_ROLE}", parts[1]):
            parts[1] = verb[0] + parts[1]
    result = []
    for part, name in zip(parts, names, strict=True):
        role, kind = _endpoint(part)
        result.append((role, name, kind))
    return result


def _declaration(span):
    if not evidence._TOOTH.search(span.quote):
        return span
    text = evidence._normal(span.quote)
    text = re.sub(r"\ban (?=[0-9]+[- ]tooth\b)", "a ", text, flags=re.I)
    text = re.sub(
        r"^(?:please )?(?:put|place|provide|machine|cut) (?=[0-9]+ teeth (?:on|for) )",
        "",
        text,
        flags=re.I,
    )
    return replace(span, quote=text)


def _shared(span):
    """Normalize only whole shared clauses. Keep the fit basis and units."""
    text = " ".join(span.quote.split())
    if _HEADER.fullmatch(text):
        return replace(span, quote="Transmission")
    if transmission.veto(text):
        return span
    text = re.sub(
        r"^(?:please )?(?:give|provide) (?:both |the |the two )gears (?:a |an )?",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"^(?:please )?(?:choose|give|leave|adopt|specify|allow|provide|use) (?:an? )?",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"^(?:please )?(?:set|hold|keep|take|make) (?:the )?", "", text, flags=re.I)
    axis, length = previous._AXIS, previous._LENGTH
    if m := re.fullmatch(
        rf"(?:the )?({axis}) (?:is to be|shall be|should be|must be|measures|at|:|=|equal to|to) ({previous._RHS})",
        text,
        re.I,
    ):
        text = f"{m[1]} equals {m[2]}"
    elif m := re.fullmatch(
        rf"(?:the )?({axis}) (?:is )?({length}) (greater|less) than (?:the )?({axis})",
        text,
        re.I,
    ):
        op = "plus" if m[3].lower() == "greater" else "minus"
        text = f"{m[1]} equals {m[4]} {op} {m[2]}"
    if previous._NORMAL.fullmatch(text) or previous._INVERTED.fullmatch(text):
        return replace(span, quote=previous._shared_clause(text))
    return span


# Single-endpoint evidence needs a caller-supplied, closed two-gear
# contract. A declaration gives no role. An explicit port or a direction
# involving the unique mate can give one, independently of mention order.
_MATE = re.compile(
    r"\b(?:its (?:mate|partner)|the (?:other|mating|opposite) (?:gear|wheel|member))\b", re.I
)
_ENTRY = re.compile(
    rf"(?:{_MEDIA} (?:enters|comes into) (?:the )?(?:pair|transmission|train|gearbox) (?:through|via|at) {_GEAR}|"
    rf"(?:feed|send|route|supply|apply|deliver) (?:the )?{_MEDIA} (?:into|to) {_GEAR} from {_SOURCE}|"
    rf"(?:couple|connect|attach) {_SOURCE} to (?:the shaft carrying )?{_GEAR}|"
    rf"{_GEAR} (?:is )?(?:the )?(?:power |torque )?input)"
)
_EXIT = re.compile(
    rf"(?:{_MEDIA} (?:leaves|exits) (?:the )?(?:pair|transmission|train|gearbox) (?:through|via|at) {_GEAR}|"
    rf"(?:take|draw|collect) (?:the )?(?:output|output torque|output power|output motion) from {_GEAR}|"
    rf"(?:couple|connect|attach) {_SINK} to (?:the shaft carrying )?{_GEAR}|"
    rf"{_GEAR} (?:is )?(?:the )?(?:power |torque )?output)"
)


def _complete(quote, pattern, members):
    text = evidence._normal(quote)
    (name,) = pattern.findall(text)
    mate = next(m.name for m in members if m.name != name)
    # Only a complete, verified relation can resolve the mate. Never
    # substitute general pronouns, an external object or an ordinal.
    expanded, count = _MATE.subn(mate, text)
    if count:
        require(count == 1)
        bindings = _connections(expanded, pattern)
        return [(role, gear, "mate" if gear == mate else via) for role, gear, via in bindings]
    frame = pattern.sub("@", text).lower().removeprefix("please ")
    if _ENTRY.fullmatch(frame):
        role, kind = "driver", "source"
    elif _EXIT.fullmatch(frame):
        role, kind = "driven", "load"
    else:
        frame = re.sub(r"\bmotor shaft$", "input shaft", frame)
        frame = re.sub(r"\bload shaft$", "output shaft", frame)
        role, kind = _endpoint(frame.removesuffix(" directly"))
    other = "driven" if role == "driver" else "driver"
    return [(role, name, kind), (other, mate, "complement")]


def _verify(spans, declared, candidate, two_gears):
    members = candidate.driver, candidate.driven
    names = "|".join(re.escape(m.name) for m in members)
    pattern = re.compile(rf"\b(?:{names})\b")
    normalized = list(declared)
    edges = []
    for i in candidate.flow:
        span = spans[i - 1]
        if two_gears and len(candidate.flow) == 1 and len(pattern.findall(span.quote)) == 1:
            bindings = _complete(span.quote, pattern, members)
        else:
            bindings = _connections(span.quote, pattern)
        roles = []
        for role, name, kind in bindings:
            edges.append(dict(role=role, component=name, via=kind, sentence=i))
            roles.append(f"{name} is the {role}")
        normalized[i - 1] = replace(span, quote=" and ".join(roles))
    # The original verifier enforces inventory closure, distinct names and
    # roles, and the absence of omitted counterevidence outside these clauses.
    proof = evidence.verify(normalized, candidate)
    for role, member in zip(ROLES, members, strict=True):
        span = spans[member.sentence - 1]
        for field, token in (
            ("name_start", member.name),
            ("count_start", member.count),
        ):
            proof[role][field] = (
                span.start + re.search(rf"\b{re.escape(token)}\b", span.quote).start()
            )
    if any(edge["via"] in ("mate", "complement") for edge in edges):
        proof["assumption"] = "Caller confirmed exactly two gears with opposite roles"
    return proof | dict(connections=edges)


# Cardinality is a separate requirement. Accept only a *whole* inventory
# statement, never a count embedded in an unparsed qualification or an
# extra component request. Keep its citation distinct from the flow edge.
_PAIR = r"(?:(?:exactly |only |just )?(?:two|2) |(?:a |one )?pair of )(?:keyed |external |spur ){0,3}gears"
_ASSEMBLY = r"(?:a |the |this )?(?:single[- ]stage |external |spur |keyed |gear ){0,4}transmission"
_IMPERATIVE = r"(?:(?:please )?(?:use|fit|model|build|design|create|make|specify|draw|prepare|lay out|i need|i want) )?"
_INVENTORY = re.compile(
    rf"(?:{_IMPERATIVE}{_ASSEMBLY} (?:with|using|containing|having|consisting of|made up of|has|uses|contains|includes|consists of) {_PAIR}|"
    rf"{_IMPERATIVE}(?:a |the )?(?:keyed |external |spur ){{0,3}}(?:two|2)[- ]gear (?:keyed |external |spur ){{0,3}}transmission|"
    rf"(?:{_IMPERATIVE}|there are |it (?:has|uses|contains|consists of) ){_PAIR}"
    rf"(?: (?:in|for) {_ASSEMBLY})?|"
    r"(?:the )?gear count(?: is|:) (?:exactly )?(?:two|2))",
    re.I,
)


def _clauses(spans, candidate, proof, two_gears):
    support = candidate.support()
    inventory = []
    clauses = []
    for span in spans:
        if span.index in support:
            clauses.append(span)
        elif two_gears and _INVENTORY.fullmatch(evidence._normal(span.quote)):
            inventory.append(span.index)
            clauses.append(replace(span, quote="Transmission"))
        else:
            clauses.append(_shared(span))
    if inventory:
        proof["inventory_sentences"] = inventory
    return clauses


def bind(text, proposals, *, two_gears=False):
    """Local search by default. In replay mode require the exact candidate."""
    spans = segment(text)
    declared = [_declaration(span) for span in spans]
    candidates = evidence.enumerate_candidates(declared)
    sources = {}
    if proposals is not None:
        for source, raw in sorted(proposals.items()):
            try:
                sources.setdefault(previous.parse(raw), []).append(source)
            except FAIL:
                continue
    accepted = []
    for candidate in candidates:
        if proposals is not None and candidate not in sources:
            continue
        try:
            proof = _verify(spans, declared, candidate, two_gears)
            proof["sources"] = sources.get(candidate, ["rules"])
            clauses = _clauses(spans, candidate, proof, two_gears)
            plan = previous._bind(text, clauses, candidate, proof)
            plan.book.spans = spans
            accepted.append((plan, proof))
        except FAIL:
            continue
    require(len(accepted) == 1)
    return accepted[0]
