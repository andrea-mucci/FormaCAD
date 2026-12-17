"""One fixed interpreter panel. Verify the source, then the editable operations."""

import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from math import prod

from . import assertions, clarify, fusion, geometry, mentions, reader, resolver, semantics
from . import evidence as citations
from .decision import FAIL, render
from .evidence_check import marks
from .facts import Ledger
from .ground import Reading, segment
from .intent import project, source_for
from .obligations import STRONG, Issue
from .phrases import compile_source
from .review import BLOCK, Desk, hold, partial, review_state
from .spec import FIELDS, TERM, UNITS, Design, envelope, require
from .witness import has


def local_ledger(text):
    segment(text)
    try:
        return reader.source_only(text)
    except FAIL:
        return None


def prove_binding(f, k, b, p):
    # A clause with a size and a pattern may also contain a linked
    # measurement. A valid local proof must attach to the right half.
    s = p.quote.lower()
    if k in ("flutes", "ribs", "bands") and " with " in s and not TERM.fullmatch(b):
        before = p.quote[: s.index(" with ")]
        if has(STRONG[k], before.lower()) and len(marks(before.lower())) == 1:
            e = resolver.check_field(f, k, b, replace(p, quote=before))
            return dict(e, clause=p.quote, fragment=before)
    return resolver.check_field(f, k, b, p)


def validate(source, view, evidence, route):
    source.enforce(view)
    if view.missing:
        partial(view)
    else:
        envelope(Design.parse(view.output()))
    receipt = semantics.validate(view, source.text, evidence)
    original = replace(view, spans=source.original)
    verified = {k: source.locate(k, e) for k, e in evidence.items()}
    for p, r in zip(source.original, receipt["sentences"], strict=True):
        r.update(quote=p.quote, interpretation=source.events[p.index])
    mentions.demands(original, receipt)
    receipt["reconciliation"] = [
        dict(
            field=k,
            source=route if not e.get("compiled") else "source equation",
            support=e.get("support", 0),
            candidates=e.get("candidates", 1),
        )
        for k, e in verified.items()
    ]
    return Ledger(original, verified), receipt


def from_local(text, ledger):
    raw = ledger.plan
    source = compile_source(text, raw.family)
    view = replace(raw, spans=source.spans)
    e = ledger.evidence.copy()
    for k, b, i in raw.facts:
        if source.original[i - 1].quote != source.spans[i - 1].quote:
            e[k] = prove_binding(raw.family, k, b, source.spans[i - 1])
    return validate(source, view, e, "source")


def unique_literal(k, p, e):
    part = e.get("fragment", p.quote).lower()
    if "offset" not in e:
        return False
    if len(marks(part)) == 1 and has(STRONG[k], part):
        return True
    suffixes = {
        "bands": r"(?:axial )?(?:bands|cycles)",
        "flutes": r"(?:twisted )?flutes",
        "ribs": r"(?:crossing |interlaced )?ribs",
    }
    if k not in suffixes:
        return False
    matches = list(re.finditer(r"\b[1-9]\d* +" + suffixes[k] + r"\b", p.quote.lower()))
    return len(matches) == 1 and matches[0].start() == e["offset"]


def domain(source, f, k, proposals, omit):
    proposed = defaultdict(set)
    for m, r in proposals:
        for field, b, i in r.facts:
            if k == field and 1 <= i <= len(source.spans) and i != omit:
                proposed[b, i].add(abs(m))
    # An explicit equation is independent evidence, including when every
    # interpreter collapsed the link into a number or reversed its endpoints.
    edge = source.edges.get(k)
    if edge:
        require(edge[1] != omit)
        proposed.setdefault(edge, set())
    for (b, i), models in sorted(proposed.items()):
        if edge and (b, i) != edge:
            continue
        p = source.spans[i - 1]
        try:
            e = prove_binding(f, k, b, p)
            if not edge and len(models) < 2 and not citations.unambiguous_expression(k, b, p):
                # Prove a single dissenting measurement by its own fragment.
                require(not TERM.fullmatch(b) and unique_literal(k, p, e))
            yield (
                k,
                b,
                i,
                dict(
                    e,
                    support=len(models),
                    candidates=len(proposed),
                    compiled=bool(edge),
                ),
            )
        except FAIL:
            continue


def candidates(source, f, state, proposals):
    missing = proposals[0][1].field
    options, omit = (
        citations.alternatives(missing, source.spans) if state.startswith("ambiguous") else ((), 0)
    )
    if not omit:
        require(not has("or|versus", source.text.lower()))
    choices = []
    for field in FIELDS[f]:
        if field == missing:
            continue
        values = list(domain(source, f, field, proposals, omit))
        if not values:
            cited = {
                i
                for _, r in proposals
                for k, _, i in r.facts
                if k == field and 1 <= i <= len(source.spans)
            }
            if len(cited) == 1:
                i = cited.pop()
                raise Issue("unverified " + field, i, source.original[i - 1].quote)
            raise ValueError("unverified assignment")
        choices.append(values)
    if prod(map(len, choices)) > 128:
        raise ValueError("search bound")
    last = None
    valid = False
    for selection in product(*choices):
        row = Reading(
            f,
            source.spans,
            tuple((k, b, i) for k, b, i, _ in selection),
            missing,
            options,
        )
        try:
            result = validate(source, row, {k: e for k, _, _, e in selection}, "reconciled")
        except FAIL as exc:
            last = exc
            continue
        valid = True
        yield result
    if not valid and last:
        raise last


def reconcile(text, inv, audit):
    statuses = Counter(review_state(audit[m]) for m in fusion.MODELS if m in audit)
    require(sum(statuses[k] for k in BLOCK) < 2)
    groups = defaultdict(list)
    for m, r in fusion.raw_views(text, inv, fusion.Policy(pointers=True)):
        if r.state in ("complete", "missing", "ambiguous") and statuses[fusion.state(r)]:
            groups[r.family, fusion.state(r)].append((m, r))
    choices = {k: rows for k, rows in groups.items() if len({abs(m) for m, r in rows}) >= 2}
    (family,) = {f for f, s in choices}
    parsed = project(family, text)
    try:
        ledger, receipt = solve(compile_source(text, family), choices)
        return ledger, receipt, "reconciled"
    except FAIL as ex:
        # Never retry a bounded-out search or choose between two valid graphs.
        if str(ex) in ("search bound", "nonunique graph"):
            raise
        if not (
            parsed[2]
            or any(
                row.requirements or row.surface != p.quote.lower()
                for p, row in zip(*parsed[:2], strict=True)
            )
        ):
            raise
    ledger, receipt = solve(source_for(family, *parsed), choices)
    for r in receipt["reconciliation"]:
        if r["field"] in parsed[2]:
            r["source"] = "typed clause"
    return ledger, receipt, "typed"


def solve(src, choices):
    # Check competing readings independently. Do not rank ambiguous valid graphs.
    good = []
    last = None
    for (f, state), rows in choices.items():
        try:
            good.extend(candidates(src, f, state, rows))
        except FAIL as exc:
            if str(exc) == "search bound":
                raise
            last = exc
    if not good and last:
        raise last
    if len(good) > 1:
        raise ValueError("nonunique graph")
    (result,) = good
    return result


def fully_bound(text):
    """A narrowly scoped direct proof without consulting a model or guessing a field.

    Require a single non-dimensional title plus fully parsed assignments.
    The same owner, coverage, envelope and operation tests apply to every route.
    """
    header, *body = segment(text)
    if not body or any(ch.isdigit() for ch in header.quote):
        return None
    s = header.quote.lower()
    if has("transmission|keyed (?:external )?spur|split (?:retaining )?clips", s):
        family = "transmission"
    elif has("spindle", s):
        family = "spindle"
    elif has("spur gears?|spur pair", s) and has("fixed", s):
        family = "gears"
    elif has("plate|slab", s) and has("pocket|recess", s):
        family = "plate"
    else:
        return None
    try:
        parsed = project(family, text)
        _, parts, bindings = parsed
        require(not parts[0].claims and all(row.claims for row in parts[1:]))
        require(set(bindings) == set(FIELDS[family]))
        source = source_for(family, *parsed)
        facts = tuple((k, *bindings[k]) for k in FIELDS[family])
        view = Reading(family, source.spans, facts)
        evidence = {k: prove_binding(family, k, v, source.spans[i - 1]) for k, v, i in facts}
        return validate(source, view, evidence, "typed clause")
    except FAIL:
        return None


class Verified(Desk):
    """Sessions expire after a single typed response. Every output is advisory."""

    def _check(self, text, inv, audit, revision, prior=None, reply=None):
        original = text
        try:
            require(type(revision) is str and 0 < len(revision) <= 256)
            if prior:
                z = clarify.answer(self, prior, reply)
                receipt = resolver.finish(prior, self.receipt, z)
                return dict(
                    z,
                    coverage=receipt,
                    reasoning=geometry.inspect_design(Design.parse(z["line"])),
                )
            require(type(inv) is dict and type(audit) is dict)
            text, checks = assertions.split(text)
            ledger = local_ledger(text)
            if ledger is not None:
                ledger, receipt = from_local(text, ledger)
                route = "source"
            else:
                compiled = fully_bound(text)
                if compiled is not None:
                    ledger, receipt = compiled
                    route = "direct typed"
                else:
                    ledger, receipt, route = reconcile(text, inv, audit)
            plan = ledger.plan
            require(not (plan.missing and checks))
            z = render(self, ledger, text, revision, "verified operations")
            if plan.missing:
                z = clarify.question(plan, z)
                (node,) = [
                    op
                    for op in receipt["operations"]
                    if op["arguments"].get(plan.missing, {}).get("pending")
                ]
                hint = geometry.guidance(plan)
                require(set(hint["affected"]) == set(z["affected"]))
                z.update(operation=node["target"], unit=UNITS[plan.missing], guidance=hint)
                if not plan.options:
                    z["question"] += " " + hint["hint"]
                self.receipt = receipt
            else:
                z["reasoning"] = geometry.inspect_design(Design.parse(z["line"]))
                z["checks"] = assertions.confirm(checks, z["reasoning"])
            return dict(z, coverage=receipt, selected=route)
        except Issue as exc:
            self.pending = None
            raw = segment(original if not prior else text)
            if 1 <= exc.sentence <= len(raw):
                return dict(
                    hold(exc.category),
                    unresolved=dict(index=exc.sentence, quote=raw[exc.sentence - 1].quote),
                )
            return hold(exc.category)
        except FAIL:
            self.pending = None
            return hold("unproved operation or reply")
