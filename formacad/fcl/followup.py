"""Private, read-only review of a conflict and an independent omission.

The source is immutable. A reply is a new piece of evidence, never a rewrite
of a sentence. Ask for the missing length only after resolving the conflict.
"""

import copy
import json
import secrets
import sys
from fractions import Fraction

from . import dimensions, relations
from .bindings import collect
from .console import unique
from .decision import FAIL
from .evidence_check import decimal
from .spec import TERM, UNITS, digest, literal, require


def _rows(result):
    return {r["field"]: r for r in result["fields"]}


def _assign(book, field, mm, sentence):
    # Copy only the claims. The worksheet, source spans and vetoes never change.
    updated = copy.copy(book)
    updated.claims = book.claims.copy()
    updated.claims[field] = {(mm, sentence)}
    return updated


def _proposal(book, text, before, key, value, sentence, affected):
    updated = _assign(book, key, value, sentence)
    after = dimensions._result(updated, text)
    rows = _rows(after)
    require(rows[key].get("suggestion") == value)
    require(all("resolved_mm" in rows[k] for k in affected))
    require(all(rows[k] == r for k, r in _rows(before).items() if k != key and k not in affected))
    return updated, after


def _partial(book, text, result):
    """Offer two documented readings when other measurements are still absent.

    Neither alternative can be certified feasible yet. Check known nominal
    constraints and dependencies for both, without filling in the unknowns.
    """
    if book.warnings or book.unexplained or dimensions._SCOPE.search(text):
        return
    if any(r["state"] == "inconsistent" for r in result["fields"]):
        return
    rows, disputes = dimensions._resolve(book)
    if len(disputes) != 1 or any(r["state"] in ("conflict", "withheld") for r in rows.values()):
        return
    k, claims = next(iter(disputes.items()))
    if UNITS[k] != "mm" or not any(r["state"] == "unresolved" for r in rows.values()):
        return
    affected = [a for a, r in rows.items() if k in r.get("path", ())]
    choices = sorted({v for v, _ in claims})
    if len(choices) != 2 or any(TERM.fullmatch(v) for v in choices):
        return
    try:
        for v in choices:
            _, trial = _proposal(book, text, result, k, v, len(book.spans) + 1, affected)
            missing = [a for a, r in rows.items() if r["state"] == "unresolved"]
            if len(missing) == 1 and UNITS[missing[0]] == "mm":
                require(trial["question"] and trial["question"]["field"] == missing[0])
    except FAIL:
        return
    noun = relations._NAMES[k]
    if k == "face" and book.family == "spindle":
        noun = "hub axial width"
    if k == "gap":
        noun = "total diametral and keyway clearance"
    return dict(
        field=k,
        owner=rows[k]["owner"],
        kind="conflict",
        unit="mm",
        prompt=f"Which {noun} did you intend, {choices[0]} mm or {choices[1]} mm? Other inputs remain open. The full range is unknown.",
        claims=[dict(value=v, sentence=i) for v, i in claims],
        choices=choices,
        limits=None,
        affected=affected,
    )


def _present(book, text, result, confirmed):
    rows = _rows(result)
    if not confirmed and result["question"] is None:
        result["question"] = _partial(book, text, result)
    q = result["question"]
    # A two-way choice needs two separate evidence locations. A contradictory
    # list within one sentence can instead be an unrecognised range.
    if q and q["choices"]:
        sources = [c["sentence"] for c in q["claims"]]
        if len(set(sources)) != len(sources):
            result["question"] = None
    result["open_fields"] = [k for k, r in rows.items() if "suggestion" not in r]
    if confirmed:
        for c in confirmed:
            rows[c["field"]]["turn"] = c["turn"]
        result["confirmations"] = copy.deepcopy(confirmed)
        result["confirmation"] = copy.deepcopy(confirmed[-1])
        result["revision"] = digest(json.dumps([text, confirmed], sort_keys=True))
    return result


def review(text):
    """Stateless first turn. No token, approval, model query or CAD execution."""
    book = collect(text)
    return _present(book, text, dimensions._result(book, text), [])


class Session:
    def __init__(self):
        self._pending = None

    def _publish(self, book, text, result, confirmed):
        out = _present(book, text, result, confirmed)
        if q := out["question"]:
            q["token"] = secrets.token_urlsafe(24)
            self._pending = (book, text, copy.deepcopy(out), confirmed)
        return out

    def start(self, text):
        self._pending = None
        book = collect(text)
        return self._publish(book, text, dimensions._result(book, text), [])

    def reply(self, answer):
        pending, self._pending = self._pending, None
        require(pending is not None)
        book, text, before, confirmed = pending
        q = before["question"]
        require(
            type(answer) is dict
            and answer.keys() == {"token", "revision", "field", "value", "unit"}
        )
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == q["token"] and answer["revision"] == before["revision"])
        k = q["field"]
        require(answer["field"] == k and answer["unit"] in ("mm", "cm"))
        amount = Fraction(literal(answer["value"])) * (10 if answer["unit"] == "cm" else 1)
        mm = literal(decimal(amount))
        require(not q["choices"] or mm in q["choices"])
        if limits := q["limits"]:
            require(Fraction(limits["minimum"]) <= amount <= Fraction(limits["maximum"]))
        index = len(book.spans) + len(confirmed) + 1
        # Turn metadata is presentation-only, not part of a previous binding.
        for r in before["fields"]:
            r.pop("turn", None)
        updated, result = _proposal(book, text, before, k, mm, index, q["affected"])
        if q["limits"] is not None:
            require(all("suggestion" in r for r in result["fields"]))
        record = dict(
            field=k,
            value=answer["value"],
            unit=answer["unit"],
            mm=mm,
            sentence=index,
            turn=len(confirmed) + 2,
            supersedes=q["claims"],
        )
        return self._publish(updated, text, result, [*confirmed, record])

    def handle(self, obj):
        if type(obj) is dict and obj.keys() == {"text"}:
            return self.start(obj["text"])
        return self.reply(obj)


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
