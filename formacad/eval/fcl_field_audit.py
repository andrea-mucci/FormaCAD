"""Read-only evidence for a reviewer. No proposals, graph construction or decisions.

A local match can coexist with an impossible assembly, an unparsed modifier
or a conflicting sentence. Never treat it as permission to build.
"""

import json
import re
import sys
from collections import defaultdict

from formacad.fcl import clauses, requirements
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import SIZES, marks
from formacad.fcl.fusion import numeric
from formacad.fcl.intent import interpret
from formacad.fcl.mentions import conventions
from formacad.fcl.obligations import STRONG, ownership
from formacad.fcl.spec import FIELDS, UNITS, expr, require
from formacad.fcl.witness import has


def _local(family, part):
    """Match one explicit unit-bearing magnitude with exactly one eligible field."""
    s = part.quote.lower()
    require(not re.search(r"(?<!\w)(?:MM|Mm|mM|Cm|cM|CM)\b|[±≈+*/=<>~]|[-−]\s*\d", part.quote))
    require(
        not has(
            r"or|half|twice|same|plus|minus|more|less|than|remaining|ratio|equals?|double|add|subtract|times|follow|track",
            s,
        )
    )
    (m,) = marks(s)
    require(m.raw[0].isdigit() and m.unit)
    candidates = []
    for field in FIELDS[family]:
        if field == "gap" or not has(STRONG[field], s):
            continue
        if field in SIZES and not has(r"diameters?|radii|radius|od|dia|ø|⌀", s):
            continue
        try:
            conventions(family, part, [field])
            value, _ = numeric(field, m, s, s)
            binding = expr(field, value)
            ownership(family, field, binding, part)
            candidates.append((field, binding))
        except FAIL:
            continue
    (hit,) = candidates
    return hit


def review(text, fragments=True):
    plan = requirements.inspect(text)
    blocked = {p["index"] for p in plan.problems}
    cited = defaultdict(set)
    for p in plan.spans:
        if p.index in blocked:
            continue
        typed = {c.field: c.binding for c in interpret(plan.family, p).claims}
        typed.update({slot.field: slot.value for slot in plan.literals.get(p.index, ())})
        # Never suggest a numerical clearance from a conventional default.
        # Only the unambiguous owner-specific reading can establish it here.
        if "gap" in typed and not any(
            x.field == "gap" and x.convention for x in plan.literals.get(p.index, ())
        ):
            del typed["gap"]
        if typed:
            for field, value in typed.items():
                cited[field].add((p.index, value))
        elif fragments:
            for part in clauses.pieces(p):
                try:
                    field, value = _local(plan.family, part)
                    cited[field].add((p.index, value))
                except FAIL:
                    continue

    result = []
    for k, row in plan.fields.items():
        state = row["state"]
        candidates = cited[k]
        lead = dict(
            field=k,
            owner=row["owner"],
            operation=row["operation"],
            unit=UNITS[k],
            state=state,
            sources=row["sources"],
        )
        if state not in ("basis required", "conflicting sources"):
            if state == "assignment" and not candidates:
                lead["state"] = "needs review"
            if len(candidates) > 1:
                lead.update(state="conflicting sources", sources=sorted({n for n, _ in candidates}))
            elif candidates:
                ((n, v),) = candidates
                lead.update(
                    state="assignment" if state == "assignment" else "fragment",
                    sources=[n],
                    suggestion=v,
                )
        result.append(lead)
    return dict(
        status="review only",
        approved=False,
        family=plan.family,
        fields=result,
        issues=list(plan.problems),
    )


if __name__ == "__main__":
    for raw in sys.stdin:
        try:
            require(len(raw) <= 16384)
            result = review(json.loads(raw))
        except FAIL:
            result = dict(status="unrecognized source", approved=False)
        print(json.dumps(result, allow_nan=False), flush=True)
