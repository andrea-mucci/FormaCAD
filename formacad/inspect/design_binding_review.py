"""Independent checks for component labels, signed twist and fit conventions.

Only the reviewer's private copy of the *request* is converted to the graph's
units. A returned proposal must be one of the unchanged neural predictions.
"""

from dataclasses import replace
from decimal import Decimal
import re

from formacad.inspect import design_consensus as consensus
from formacad.models import design_text as text

_CLOCK = {"clockwise": -1, "cw": -1, "counterclockwise": 1, "anticlockwise": 1, "ccw": 1}
_GAP = {"clearance", "gap", "play"}
_TOL = {"tolerance", "tol", "±"}
_BUSH = {"bush", "bushing", "bushes", "bushings"}
_WALL = {"wall", "walls", "sidewall", "sidewalls", "shell"}
_RADIAL = {"radial", "radially"}
_DIAMETRAL = {"diametral", "diametrical", "diametrally", "diametrically"}
_TERMS = set(_CLOCK) | _RADIAL | _DIAMETRAL | set("above viewed seen up rise rising ±".split())
# Do not rely on these words remaining outside future training vocabularies.
_UNSUPPORTED = set(
    """cancel cancelled withdrawing skip handles feet clips triangular pin pins split
    reservoir liner lip port ports retaining knurled""".split()
)
_REVERSE = re.compile(
    r"\b(downward|downwards|descending)\b"
    r"|\b(top|rim) (?:down|to(?: the)? (?:base|bottom))\b"
    r"|\b(?:seen|viewed|looking) from (?:the )?(?:bottom|base|below|underneath)\b"
    r"|\bfrom below\b"
)


def _direction(request, program, numbers, tokens):
    # Preserve all positions while recognizing split spellings. Never treat
    # “counter-clockwise” as a clockwise instruction.
    for i, word in enumerate(tokens):
        if word != "clockwise" or not i:
            continue
        j = i - 2 if tokens[i - 1] == "-" else i - 1
        if j >= 0 and tokens[j] in {"anti", "counter"}:
            tokens[j:i] = [";"] * (i - j)
            tokens[i] = "counterclockwise"
    directions = {_CLOCK[w] for w in tokens if w in _CLOCK}
    if "twist" not in program.values:
        return not directions
    angles = [
        i
        for i, p in enumerate(request.positions)
        if p + 1 < len(request.tokens) and request.tokens[p + 1] in text.ANGLE
    ]
    if len(angles) != 1 or len(directions) > 1:
        return False
    i = angles[0]
    value = numbers[i]
    pos = request.positions[i]
    if (pos and tokens[pos - 1] in {"+", "-", "±"}) or _REVERSE.search(" ".join(tokens)):
        return False
    if directions:
        sign = directions.pop()
        if value.startswith(("+", "-")) and (value.startswith("-") != (sign < 0)):
            return False
        if sign < 0 and not value.startswith("-"):
            numbers[i] = "-" + value
    elif not value.startswith(("+", "-")):
        return False
    return float(numbers[i]) == program.values["twist"]


def _basis(clause):
    """Distinguish a radial wall from a gap stated per side."""
    words = set(clause)
    phrase = " ".join(clause).replace(" - ", " ")
    side = bool(re.search(r"\b(per|each|either) side\b", phrase))
    wall = bool(words & (_WALL | {"thickness", "thick"}))
    radial = side or bool(words & _RADIAL and (not wall or words & _GAP))
    diameter = bool(words & _DIAMETRAL) or bool(
        re.search(r"\b(on (the )?diameter|diameter (gap|clearance|play))\b", phrase)
    )
    return radial, diameter


def _label(family, words):
    """Cross-check a single tagged length, regardless of label order."""
    if words & _TOL:
        return "tolerance"
    if family == "planter":
        if words & {"drain", "drains", "drainage", "hole", "holes", "bore"}:
            return "bore"
        if words & {"height", "tall", "high"} or {"base", "rim"} <= words:
            return "height"
        if words & (_WALL | {"sides"}) or {"side", "thickness"} <= words:
            return "wall"
        if words & {"floor", "base", "bottom", "underneath"}:
            return "floor"
    if family == "shaft":
        bush = words & _BUSH
        if words & {"barrel", "barrels", "insertion"}:
            return "height"
        if words & {"flange", "flanges"} and not words & {"without", "excluding"}:
            return "flange"
        if words & _WALL or {"radial", "thickness"} <= words:
            if "shell" in words or ("housing" in words and not bush):
                return "shell"
            if bush and "housing" not in words:
                return "wall"
        if words & {"length", "long", "span", "spans", "oal"}:
            if bush and "housing" not in words:
                return "height"
            if words & {"shaft", "rod"}:
                return "length"
            if "housing" in words or words & {"span", "spans"}:
                return "span"
        if words & {"shaft", "rod"} and words & {"diameter", "od", "dia", "ø"}:
            return "diameter"
    return None


def _clauses(tokens):
    start = 0
    for end, word in enumerate(tokens):
        if word in consensus._END:
            yield start, end
            start = end + 1
    yield start, len(tokens)


def _measurements(request, program, numbers, tokens, *, diagnostic=consensus.ShaftDiagnostic()):
    family = program.ops[0]
    fit_issue = "check-saucer" if family == "planter" else "check-fit"
    found = False
    for start, end in _clauses(request.tokens):
        clause = request.tokens[start:end]
        words = set(clause)
        lengths = [
            i
            for i, p in enumerate(request.positions)
            if start <= p and p + 1 < end and request.tokens[p + 1] in text.LENGTH_UNITS
        ]
        radial, diameter = _basis(clause)
        if radial or diameter:
            # One explicit declaration, one local source. Neither the network's
            # assignment nor coincidence with some other number can identify it.
            if (
                found
                or radial == diameter
                or len(lengths) != 1
                or words & _TOL
                or "clearance" not in program.values
            ):
                if diagnostic.skip_fit:
                    continue
                return fit_issue
            found = True
            i = lengths[0]
            if radial != (family == "planter"):
                numbers[i] = str(Decimal(numbers[i]) * (2 if radial else Decimal("0.5")))
                # The older review vetoes the opposite convention. Only its
                # already converted clause may use the canonical labels.
                for j in range(start, end):
                    if radial and tokens[j] in _RADIAL:
                        tokens[j] = "diametral"
                    if radial and tokens[j] == "side":
                        tokens[j] = "diameter"
                    if diameter and tokens[j] in _DIAMETRAL | {"diameter"}:
                        tokens[j] = "radial"
            normal = replace(request, numbers=tuple(numbers))
            if not diagnostic.skip_fit and (
                text.copy_number(normal, i, "clearance") != program.values["clearance"]
            ):
                return fit_issue
        elif len(lengths) > 1:
            # Several explicit component labels without reliable boundaries
            # cannot be checked by comparing the multiset of lengths alone.
            if family == "planter" and words & _WALL and words & {"floor", "base", "bottom"}:
                return "check-planter"
            if family == "shaft" and words & _WALL and words & _BUSH and "housing" in words:
                return "check-shell"
        elif len(lengths) == 1:
            key = _label(family, words)
            if (diagnostic.skip_insertion and key == "height") or (
                diagnostic.skip_fit and key == "tolerance"
            ):
                continue
            if key and text.copy_number(request, lengths[0], key) != program.values.get(key):
                if family == "planter":
                    return "check-planter"
                return "check-fit" if key == "tolerance" else "check-" + key
    if not diagnostic.skip_fit and "clearance" in program.values and not found:
        return fit_issue
    return None


def guard(request, proposal, vocabulary, *, threshold=0.95, diagnostic=consensus.ShaftDiagnostic()):
    """Veto an inconsistent graph before the usual full quantity and intent checks."""
    program = proposal.program
    if not program:
        return proposal
    numbers, tokens = list(request.numbers), list(request.tokens)
    phrase = " ".join(tokens)
    if _UNSUPPORTED.intersection(tokens) or any(
        t in phrase for t in ("don ' t", "don ’ t", "hold off", "machine a flat")
    ):
        return text.Proposal(None, "unsupported-feature")
    if not _direction(request, program, numbers, tokens):
        return text.Proposal(None, "check-twist")
    if program.ops[0] != "shaft":
        diagnostic = consensus.ShaftDiagnostic()
    issue = _measurements(request, program, numbers, tokens, diagnostic=diagnostic)
    if issue:
        return text.Proposal(None, issue)
    checked = replace(request, numbers=tuple(numbers), tokens=tuple(tokens))
    return consensus.guard(
        checked, proposal, set(vocabulary) | _TERMS, threshold=threshold, diagnostic=diagnostic
    )


def decide(request, proposals, vocabulary, *, votes, threshold):
    eligible = [guard(request, p, vocabulary, threshold=0) for p in proposals]
    return consensus.vote(eligible, votes=votes, threshold=threshold)
