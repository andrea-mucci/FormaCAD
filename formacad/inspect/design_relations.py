"""Component ownership checks for Gen-69 drafts only.

Check each competing thickness against a distinct labelled measurement. Context
can carry through a coordinated list, never across sentences or drawing rows.
The model's assignments and the relative magnitudes are not evidence of ownership.
"""

from dataclasses import replace
import re

from formacad.inspect import design_binding_review as review, design_consensus as consensus
from formacad.models import design_text as text

_BARREL = {"barrel", "barrels"}
_SLEEVE = review._BUSH | _BARREL
_LENGTH = {"length", "long", "span", "spans", "oal", "insertion", "depth"}
_THICK = {"thickness", "thick", "gauge"}
_FLOOR = {"floor", "base", "bottom", "underneath"}
_UNSUPPORTED = frozenset(
    """shoulder shoulders pedestal fins foot divider embossed collars keys
    splines spline stepped keyways bosses tapped lubrication grease spout""".split()
)
_EDGE = re.compile(r"\braised (?:edge|rim)\b")
_ROUND = re.compile(r"\bround (?:the )?(?:outside |outer |all )?(?:edges?|corners?)\b")


def _shaft_wall(words, owner):
    """Distinguish axial barrel length from radial barrel wall thickness."""
    bush = bool(words & _SLEEVE)
    housing = bool(words & {"housing", "tube", "shell"})
    if bush or housing:
        owner = None if bush and housing else "wall" if bush else "shell"
    elif words & {"shaft", "rod", "spacer"}:
        owner = None
    wall = bool(words & review._WALL or ("radial" in words and words & _THICK))
    if not wall:
        return owner, None
    if not owner or words & (_LENGTH | {"flange", "flanges", "spacer"} | review._GAP | review._TOL):
        return owner, "ambiguous"
    return owner, owner


def _planter_wall(words, clause):
    if words & review._GAP or words & {"drain", "drains", "drainage", "bore", "hole", "holes"}:
        return None
    if {"base", "rim"} <= words or words & {"height", "tall", "high"}:
        return None
    floor = bool(words & _FLOOR)
    side = bool(words & (review._WALL | {"sides"}) or ("side" in words and words & _THICK))
    if floor and side:
        if "bottom wall" in " ".join(clause) and not words & {
            "sides",
            "side",
            "sidewall",
            "sidewalls",
        }:
            return "floor"
        return "ambiguous"
    return "floor" if floor else "wall" if side else None


def _shaft_annotations(tokens):
    """Recognize only explicit, delimited exclusions, preserving every quantity."""
    for start, end in review._clauses(tokens):
        clause = tokens[start:end]
        if (
            clause[:4] == ["no", "spacer", "between", "the"]
            and len(clause) == 5
            and clause[-1] in {"bushings", "bushes", "barrels"}
        ):
            # Expose "no spacer" to the old intent check as a whole clause.
            tokens[start + 2] = ";"
        if clause.count(text.SPECIAL[2]) != 1:
            continue
        for i in range(start + 2, end):
            if tokens[i - 1 : i + 1] != ["length", "without"] or tokens[i - 2] not in _SLEEVE:
                continue
            flange = i + 1
            if flange < end and tokens[flange] == "the":
                flange += 1
            if flange < end and tokens[flange] == "flange":
                tokens[i] = "excluding"


def _checked_labels(request, program):
    """Require independent sources even when the dimensions happen to be equal."""
    shaft = program.ops[0] == "shaft"
    tokens = list(request.tokens)
    if shaft:
        # A normalized label must not supply a missing part declaration.
        if not review._BUSH.intersection(tokens):
            return None
        _shaft_annotations(tokens)
    found = set()
    owner = None
    for start, end in review._clauses(request.tokens):
        if not start or tokens[start - 1] not in {",", "and"}:
            owner = None
        words = set(tokens[start:end])
        lengths = [
            i
            for i, pos in enumerate(request.positions)
            if start <= pos and pos + 1 < end and tokens[pos + 1] in text.LENGTH_UNITS
        ]
        if shaft:
            owner, key = _shaft_wall(words, owner)
        else:
            key = _planter_wall(words, tokens[start:end])
        if not lengths or not key:
            continue
        if key == "ambiguous" or key in found or len(lengths) != 1:
            return None
        if text.copy_number(request, lengths[0], key) != program.values[key]:
            return None
        found.add(key)
        if shaft and key == "wall":
            # The older review treats every occurrence of "barrel" as a
            # length. Disambiguate only after checking explicit wall evidence.
            for j in range(start, end):
                if tokens[j] in _BARREL:
                    tokens[j] = "bushing"
        if not shaft and key == "floor" and "wall" in words:
            # "Bottom wall" is a floor specification, not a side wall.
            for j in range(start + 1, end):
                if tokens[j - 1 : j + 1] == ["bottom", "wall"]:
                    tokens[j] = "floor"
    if found != {"wall", "shell" if shaft else "floor"}:
        return None
    return replace(request, tokens=tuple(tokens))


def guard(request, proposal, vocabulary, *, threshold=0.95, diagnostic=consensus.ShaftDiagnostic()):
    """Accept only the original proposal after ownership and all existing checks."""
    program = proposal.program
    if not program:
        return proposal
    phrase = " ".join(request.tokens)
    if _UNSUPPORTED.intersection(request.tokens) or _ROUND.search(phrase) or _EDGE.search(phrase):
        return text.Proposal(None, "unsupported-feature")
    family = program.ops[0]
    if family in {"shaft", "planter"}:
        request = _checked_labels(request, program)
        if request is None:
            return text.Proposal(None, "check-shell" if family == "shaft" else "check-planter")
    terms = set(vocabulary) | {"excluding", "bushing", "floor"}
    return review.guard(request, proposal, terms, threshold=threshold, diagnostic=diagnostic)


def decide(request, proposals, vocabulary, *, votes, threshold):
    eligible = [guard(request, p, vocabulary, threshold=0) for p in proposals]
    return consensus.vote(eligible, votes=votes, threshold=threshold)
