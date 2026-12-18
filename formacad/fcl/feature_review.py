"""Optional feature-first dimension review. Keep ambiguous choices unresolved."""

import copy
import json
import re
import secrets
import sys

from . import (
    bindings,
    dimensions,
    features,
    formula_claims,
    frame_math,
    reference_review,
)
from .console import unique
from .decision import FAIL
from .ground import segment
from .parametric import Equation
from .projection import family_of
from .spec import TERM, require
from .worksheet import worksheet


def _foreign(family, q):
    if family == "plate":
        return re.search(
            r"\b(?:(?:plate|blank|slab|stock|outside|outer) (?:diameter|depth)|(?:diameter|depth) of (?:the )?(?:stock|slab|blank|plate))\b",
            q,
            re.I,
        )
    if family in ("gears", "transmission"):
        single = r"(?:input|output|left|right|driver|driving|driven|pinion|follower)(?: hand)?(?: gear| wheel)?"
        measure = r"(?:shaft|bore|face width)(?: diameter| od)?"
        return re.search(
            r"\b(?:"
            + single
            + r"(?:'s)? "
            + measure
            + "|"
            + measure
            + r" (?:on|of|for) (?:the )?"
            + single
            + r")\b",
            q,
            re.I,
        )


def _read(book, span, sentence):
    """Accept a sentence atomically, including all coordinated assignments."""
    if not sentence.covered:
        return
    f = book.family
    q = span.quote
    roles = {k for m in sentence.mentions for k in m.fields}
    pairs = sum(len(r.sources) == 2 for r in sentence.frames)
    if pairs:
        q = re.sub(r"\b(?:either|or)\b", " ", q, flags=re.I)
    if (
        dimensions._qualified(q)
        or bindings._UNCLEAR.search(q)
        or dimensions._indirect(f, q)
        or dimensions._SCOPE.search(q)
        or re.search(
            r"\b(?:tools?|drills?|cutter|end mill|boss|fixture recess|per side|offset from)\b",
            q,
            re.I,
        )
    ):
        return
    if "gap" in roles and not re.search(
        r"\b(?:total|diametral|diametrical) (?:(?:fit|assembly|diametral) )?(?:clearance|gap)\b",
        q,
        re.I,
    ):
        return
    if any(m.antecedent for m in sentence.mentions):
        previous = sentence.index - 1
        if previous in book.unexplained or any(i == previous for i, _ in book.warnings):
            return
        for m in sentence.mentions:
            if m.antecedent == previous and any(
                k in book.withheld or not any(i == previous for _, i in book.claims[k])
                for k in m.fields
            ):
                return
    values = []
    refs = []
    for frame in sentence.frames:
        terms = frame_math.interpret(frame)
        if not terms:
            return
        if len(terms) == 1:
            values.append((frame.target, terms[0]))
        else:
            edges = tuple(Equation.parse(frame.target, term) for term in terms)
            refs.append(formula_claims.Reference(frame.target, span.index, edges))
    for m in sentence.mentions:
        if m.antecedent == span.index and any(
            not any(key == k and not TERM.fullmatch(raw) for key, raw in values) for k in m.fields
        ):
            return
    return values, refs


def collect(text):
    inventory = features.identify(family_of(text), text)
    sheet = worksheet(text)
    book = dimensions.Ledger(sheet["family"], segment(text), sheet)
    require(book.family == inventory.family)
    refs = []
    for span, sentence in zip(book.spans, inventory.sentences, strict=True):
        try:
            require(len(span.quote) <= 768)
            named = {k for m in sentence.mentions for k in m.fields}
            if formula_claims._unsafe_owner(book.family, span.quote) or _foreign(
                book.family, sentence.normalized
            ):
                book.block(
                    span,
                    "uncertain ownership or operation",
                    dimensions._scope(book.family, span.quote) | named,
                )
                continue
            if result := _read(book, span, sentence):
                vals, choices = result
                for field, binding in vals:
                    book.add(field, binding, span.index)
                refs.extend(choices)
                continue
            # Keep whole earlier readings, never patch together fragments
            # from two different interpretations of the same sentence.
            if ref := formula_claims._reference(book, span):
                refs.append(ref)
                continue
            formula_claims._scan(book, span)
            # Old guards cannot name every newly recognized synonym.
            # Expand their veto, even if a different sentence was clear.
            if any(i == span.index for i, _ in book.warnings):
                book.withheld.update(named)
            elif span.index in book.unexplained:
                # A partially read list can still contain an unrelated
                # well-supported field. Never narrow an existing veto.
                booked = {k for k in named if any(i == span.index for _, i in book.claims[k])}
                book.withheld.update(named - booked)
            for frame in sentence.frames:
                if (
                    not frame.sources
                    and re.fullmatch(r".+ (?:for|as) @", frame.pattern)
                    and not any(i == span.index for _, i in book.claims[frame.target])
                ):
                    book.block(span, "unresolved relationship", {frame.target})
        except FAIL:
            book.block(span, "invalid measurement", set())
        bindings._veto_station(book, span)
    return book, refs


def review(text):
    book, refs = collect(text)
    return reference_review._initial(book, text, refs)


class Session(reference_review.Session):
    def start(self, text):
        self._pending = self._reference = None
        book, refs = collect(text)
        result = reference_review._initial(book, text, refs)
        if q := result["question"]:
            q["token"] = secrets.token_urlsafe(24)
            if refs:
                self._reference = (book, text, refs[0], copy.deepcopy(result))
            else:
                self._pending = (book, text, copy.deepcopy(result), [])
        return result


def run(lines):
    session = Session()
    for raw in lines:
        try:
            require(len(raw) <= 32768)
            yield session.handle(json.loads(raw, object_pairs_hook=unique))
        except FAIL:
            session = Session()
            yield dict(status="hold", approved=False)


if __name__ == "__main__":
    for result in run(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
