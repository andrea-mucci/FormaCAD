"""One session. No benchmark or filesystem dependencies. All results are advisory."""

import copy
import secrets

from .feasible import CONVENTIONS
from .gate import BASIS10
from .reliable import dependencies
from .review import ERRORS, Pending, ask, partial
from .spec import FIELDS, TERM, Design, envelope

FAIL = ERRORS + (IndexError, StopIteration, AttributeError)


def show(r, e, via):
    d = Design.parse(r.output())
    envelope(d)
    return dict(
        status="advisory",
        reason=via,
        line=d.line,
        approved=False,
        scope=CONVENTIONS[r.family],
        measurement_basis=BASIS10[r.family],
        evidence=e,
        proof=r.proof(),
        dependencies=dependencies(d),
        next="Inspect quoted evidence and both geometry receipts before making any change.",
    )


def render(reader, ledger, text, rev, mode):
    r = ledger.plan
    evidence = copy.deepcopy(ledger.evidence)
    if not r.missing:
        return show(r, evidence, mode)
    partial(r)
    key = secrets.token_urlsafe(24)
    reader.pending = Pending(key, rev, text, r)
    reader.frozen = copy.deepcopy(evidence)
    changed = [k for k in FIELDS[r.family] if depends(r, k, r.missing)]
    return dict(
        status="ask",
        reason=mode,
        key=key,
        field=r.missing,
        question=ask(r),
        affected=changed,
        evidence=evidence,
        approved=False,
        scope=CONVENTIONS[r.family],
        measurement_basis=BASIS10[r.family],
    )


def depends(r, k, driver):
    for _ in r.facts:
        term = TERM.fullmatch(r.factmap().get(k, ""))
        if not term:
            return False
        k = term[1]
        if k == driver:
            return True
    return False
