"""Read-only, clause-specific guidance for a stalled closed-pair review.

This is deliberately separate from a Session. No values can be submitted
to this interface. A writer must preserve all requirements, review any
revision and submit a new request to the normal verifier.
"""

import re

from . import drive_evidence, drive_paths, mesh_review, pair_clauses, pair_evidence
from . import relation_review as previous
from .decision import FAIL
from .ground import segment
from .spec import require
from .transmission import FAMILY, ROLES

_HINTS = {
    "scope": "Describe the stage and inventory separately. Keep every additional part and requirement explicit.",
    "declaration": "Give the exact name and tooth count together for this gear. Keep any drive assignment separate.",
    "relationship": "Name both participants and describe how they connect. Include any known drive direction or restrictions.",
}


def _target(spans):
    declarations = []
    rest = []
    for span in spans:
        text = drive_evidence._normal(span.quote)
        if pair_clauses.declaration(text):
            declarations.append(span)
        elif (
            drive_evidence._TOOTH.search(text)
            and re.search(r"\b[1-9][0-9]*\b(?!\.[0-9]|\s*(?:mm|cm)\b)", text)
            and not re.search(r"\d\s*(?:mm|cm)\b", text, re.I)
        ):
            return "declaration", span
        elif re.search(r"\btransmission\b", text, re.I) and not re.search(
            r"\d\s*(?:mm|cm)\b", text, re.I
        ):
            if not any(
                r.fullmatch(text)
                for r in (
                    pair_clauses._HEADING,
                    previous._SCOPE,
                    drive_paths._INVENTORY,
                    drive_paths._HEADER,
                )
            ):
                return "scope", span
        else:
            rest.append(span)
    if len(declarations) != 2:
        return
    members = previous._members([pair_evidence._declaration(s) for s in spans])
    names = re.compile(r"\b(?:" + "|".join(re.escape(m.name) for m in members) + r")\b")
    for span in rest:
        text = drive_evidence._normal(span.quote)
        if names.search(text) or re.search(
            r"\b(?:input|output|driv\w*|roles?|power|torque|mesh\w*|engage\w*|mating|pair\w*|rotate\w*)\b",
            text,
            re.I,
        ):
            if re.search(r"\d\s*(?:mm|cm)\b", text, re.I):
                continue
            try:
                pair_evidence._candidate(text, names)
            except FAIL:
                return "relationship", span


def _hint(text, view):
    if (
        view["family"] != FAMILY
        or view["question"]
        or view.get("component_proof")
        or not set(ROLES) <= set(view["open_fields"])
    ):
        return
    try:
        target = _target(segment(text))
    except FAIL:
        return
    if target:
        kind, span = target
        if any(f.get("sentence") == span.index and "suggestion" in f for f in view["fields"]):
            return
        return dict(
            action="revise_request",
            approved=False,
            revision=view["revision"],
            kind=kind,
            clause=vars(span).copy(),
            prompt=f"Please restate sentence {span.index}. {_HINTS[kind]} Preserve all other requirements and resubmit the complete request.",
        )


def guide(text, *, two_gears=False):
    """Offer one open-ended request for a rewrite, or None. No choices or tokens."""
    if two_gears is not True:
        return None
    return _hint(text, mesh_review.review(text, two_gears=True))


def compare(original, revised, *, two_gears=False):
    """Compare a writer's full resubmission without replacing the old review.

    The caller must display and check the complete textual change, even if
    every known field survives. An unsupported constraint may have no row.
    Both worksheets are recomputed privately from text, never from client
    fields. A lost, altered or detached suggestion blocks the new preview.
    """

    require(two_gears is True)
    before = mesh_review.review(original, two_gears=True)
    hint = _hint(original, before)
    require(hint is not None)
    a = hint["clause"]
    spans = segment(revised)
    require(len(spans) == len(before["sentences"]))
    b = spans[a["index"] - 1]
    require(a["quote"] != b.quote)
    require(original[: a["start"]] == revised[: b.start])
    require(original[a["end"] :] == revised[b.end :])
    after = mesh_review.review(revised, two_gears=True)
    require(after["family"] == FAMILY)
    return _comparison(before, after, a, b)


def _comparison(before, after, source, target):
    new = {f["field"]: f for f in after["fields"]}
    changed = [
        f["field"] for f in before["fields"] if "suggestion" in f and f != new.get(f["field"])
    ]
    return dict(
        approved=False,
        requires_manual_review=True,
        original_revision=before["revision"],
        revised_revision=after["revision"],
        original_clause=source.copy(),
        revised_clause=vars(target).copy(),
        blocked_fields=changed,
        preview=None if changed else after,
    )
