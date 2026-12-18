"""Offline mechanical review. No execution, training or automatic approval."""

import copy
import json
import re
import secrets
import sys

from . import assembly_slots as slots
from . import cited_math, cited_review, dimensions, followup
from .console import unique
from .decision import FAIL
from .ground import segment
from .locators import MODELS, schema
from .spec import FIELDS, require

_GEARS = {"transmission", "gears"}
_COUNTS = {"driver", "driven"}
_CONVENTION = "Specify the total diametral and keyway clearance and restate any link to it."


def _scope(family, sentence):
    found = dimensions._scope(family, sentence)
    if re.search(r"\bkeyways? (?:widths?|sizes?)\b", sentence, re.I):
        found.add("key")
    if re.search(r"\b(?:swap|switch|reverse|exchange|reassign)\b", sentence, re.I):
        found.update(_COUNTS)
    for m in slots._LABELS.finditer(sentence.lower()):
        found.add(m.lastgroup)
    if re.search(r"\b(?:teeth|tooth(?! (?:module|face|profile|width|pitch)))\b", sentence, re.I):
        found.update(_COUNTS)
    return found.intersection(FIELDS[family])


def _trial(book, text, option, index):
    # Recompute all links and nominal inequalities independently for each ordering.
    for k in ("driver", "driven"):
        book = followup._assign(book, k, option[k], index)
    after = dimensions._result(book, text)
    require(not after["question"])
    for r in after["fields"]:
        if r["field"] in _COUNTS:
            require(r.get("suggestion") == option[r["field"]])
        elif not book.warnings:
            require("suggestion" in r)
    return after


def _ask(book, text, pair, index, before):
    # Ownership and fit convention are independent. If the fit convention
    # alone is unknown, resolving the counts must leave its branch open.
    require(not book.unexplained and not any(book.claims[k] for k in _COUNTS))
    require(all(reason == _CONVENTION for _, reason in book.warnings))
    require(book.withheld <= {"gap", "backlash"})
    require(set(before["open_fields"]) == _COUNTS | book.withheld)
    require(not dimensions._SCOPE.search(text))
    a, b = pair.values
    options = [dict(driver=a, driven=b), dict(driver=b, driven=a)]
    for option in options:
        trial = _trial(book, text, option, index)
        unchanged = followup._rows(trial)
        for k, r in followup._rows(before).items():
            if k not in _COUNTS:
                require(unchanged[k] == r)
    return dict(
        kind="ownership",
        field="driver",
        unit="count",
        owner="input gear",
        sentence=index,
        affected=["driven"],
        options=options,
        prompt=f"Which gear drives the pair, the one with {a} teeth or the one with {b}? The other count goes to the output gear."
        + (" The fit still needs clarification." if book.warnings else ""),
    )


def _attach(view, evidence):
    for field in view["fields"]:
        k = field["field"]
        if "suggestion" in field and k in evidence:
            field["evidence"] = copy.deepcopy(evidence[k])
    return view


def _read(text, outputs):
    spans = segment(text)
    family = schema(text)
    if outputs is not None:
        require(type(outputs) is dict and outputs.keys() == set(MODELS))
        require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
    if family not in _GEARS | {"spindle"} or (
        family == "spindle" and not any(slots.unsafe(s.quote, family) for s in spans)
    ):
        return cited_review.review(text, outputs), None
    # Keep the original citations and full-sentence context intact. A model
    # cannot license a different part, or choose how to order an unnamed pair.
    try:
        prior = cited_review.review(text, outputs)
    except FAIL:
        prior = None
    book = cited_review._blank(family, text)
    evidence = {}
    pending = []
    total = any(
        slots._TOTAL.search(m[0])
        for span in spans
        for m in slots._LABELS.finditer(slots._fit_scope(span.quote.lower()))
        if m.lastgroup == "gap"
    )
    for span in spans:
        i, s = span.index, span.quote
        old = (
            {r["field"]: r for r in prior["fields"] if r.get("sentence") == i and "suggestion" in r}
            if prior
            else {}
        )
        if family in _GEARS and slots.prohibited_counts(s):
            book.block(span, "unverified or prohibited tooth counts", _scope(family, s) | _COUNTS)
            continue
        pair = slots.teeth(s) if family in _GEARS else None
        if pair and not pair.ordered:
            pending.append((pair, i))
            continue
        if slots.heading(s):
            continue
        if slots.unsafe(s, family) or len(s) > 768:
            book.block(span, "uncertain or component-specific measurement", _scope(family, s))
            continue
        if (
            family in _GEARS
            and re.search(r"\b(?:tooth counts?|teeth)\b", s, re.I)
            and re.search(
                r"\b(?:between|range|through|at least|rather than|at most)\b|\d+\s*(?:-|to)\s*\d+",
                s,
                re.I,
            )
        ):
            book.block(span, "uncertain tooth count", _COUNTS)
            continue
        try:
            require(family in _GEARS)
            terms = pair.bindings() if pair else slots.assignments(family, span, total)
        except ValueError:
            terms = {}
        if family in _GEARS and not terms and slots.mixed_counts(s):
            book.block(span, "unverified tooth count units", _scope(family, s) | _COUNTS)
            continue
        if terms:
            if any(
                k not in terms or (terms[k] is not None and r["suggestion"] != terms[k])
                for k, r in old.items()
            ):
                book.block(span, "conflicting component readings", set(old) | set(terms))
                continue
            for k, value in terms.items():
                if value is None:
                    book.block(span, _CONVENTION, {"gap", k})
                    continue
                book.add(k, value, i)
                if old.get(k, {}).get("evidence"):
                    evidence[k] = old[k]["evidence"]
            continue
        if (
            not prior
            or i in prior["unresolved_sentences"]
            or cited_math.non_nominal(s)
            or cited_math.external_owner(family, s)
        ):
            # Do not let an unparsed second claim override or release a
            # branch. Keep headings without measurements out of that branch.
            if (
                re.search(r"\d|[=+*/]", s)
                or cited_math.non_nominal(s)
                or (prior and i in prior["unresolved_sentences"])
            ):
                book.block(span, "unresolved assembly requirement", _scope(family, s))
            continue
        if not old and re.search(r"\d|[=+*/]", s):
            book.block(span, "unbound measurement", _scope(family, s))
            continue
        for k, r in old.items():
            value = r["suggestion"]
            if k == "gap" and not slots._TOTAL.search(s):
                book.block(span, _CONVENTION, {"gap"})
                continue
            if k in _COUNTS:
                # A bare tooth count on an arbitrary gear is never evidence
                # for the driver. Require a role in the same sentence.
                match = slots._INPUT if k == "driver" else slots._OUTPUT
                if not re.search(r"\b(?:" + match + r")\b", s, re.I):
                    book.block(span, "unnamed gear", _COUNTS)
                    continue
            book.add(k, value, i)
            if "evidence" in r:
                evidence[k] = r["evidence"]
    if pending and (len(pending) > 1 or any(book.claims[k] for k in _COUNTS)):
        for _, i in pending:
            book.block(spans[i - 1], "competing tooth count assignments", _COUNTS)
    # A previous disputed role cannot disappear simply because one of
    # the sentences parsed more cleanly via the assembly grammar.
    if prior:
        for r in prior["fields"]:
            if r["state"] == "disputed":
                book.withheld.add(r["field"])
    view = followup._present(book, text, dimensions._result(book, text), [])
    state = None
    if pending:
        view["question"] = None
        if len(pending) == 1:
            pair, index = pending[0]
            try:
                view["question"] = _ask(book, text, pair, index, view)
                state = (book, text, evidence)
            except FAIL:
                pass
        view["unresolved_sentences"] = sorted(
            set(view["unresolved_sentences"]) | {i for _, i in pending}
        )
        if not view["question"]:
            view["warnings"].append(
                dict(sentence=pending[0][1], reason="unresolved tooth count ownership")
            )
    return _attach(view, evidence), state


def review(text, outputs=None):
    """Read without state. All assembly results are suggestions for a reviewer."""
    return _read(text, outputs)[0]


def staged(text, read):
    """Stop only at full coverage or a locally proven two-way ownership question."""

    def done(view):
        return (view.get("question") or {}).get("kind") == "ownership" or not (
            view["open_fields"] or view["question"] or view["unresolved_sentences"]
        )

    local = review(text)
    if done(local):
        return local, ()
    answers = {name: read(name) for name in ("27", "12")}
    pair = review(text, answers | {"14": "[]"})
    if done(pair):
        return pair, tuple(answers)
    answers["14"] = read("14")
    return review(text, answers), tuple(answers)


class Session:
    """One-use transaction that assigns both counts together, never a new quantity."""

    def __init__(self):
        self._pending = None

    def start(self, text, outputs=None):
        self._pending = None
        view, state = _read(text, outputs)
        if state:
            view["question"]["token"] = secrets.token_urlsafe(24)
            self._pending = (*state, copy.deepcopy(view))
        return view

    def reply(self, answer):
        pending, self._pending = self._pending, None
        require(pending is not None)
        book, text, evidence, before = pending
        q = before["question"]
        require(type(answer) is dict and answer.keys() == {"token", "revision", "field", "value"})
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == q["token"] and answer["revision"] == before["revision"])
        require(answer["field"] == "driver")
        options = [o for o in q["options"] if o["driver"] == answer["value"]]
        require(len(options) == 1)
        chosen = options[0]
        after = _trial(book, text, chosen, q["sentence"])
        confirmed = [
            dict(field=k, value=v, unit="count", turn=2, sentence=q["sentence"])
            for k, v in chosen.items()
        ]
        return _attach(followup._present(book, text, after, confirmed), evidence)


def run(lines):
    session = Session()
    for line in lines:
        try:
            require(len(line) <= 65536)
            obj = json.loads(line, object_pairs_hook=unique)
            require(type(obj) is dict)
            if obj.keys() in ({"text"}, {"text", "outputs"}):
                require("outputs" not in obj or type(obj["outputs"]) is dict)
                yield session.start(**obj)
            else:
                yield session.reply(obj)
        except FAIL + (RecursionError,):
            session = Session()
            yield dict(status="hold", approved=False)


if __name__ == "__main__":
    for result in run(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
