"""Opt-in structured review. The previous supervised command stays available."""

import copy
import json
import sys
from fractions import Fraction

from . import assertions, basis, geometry, mentions, operations, requirements
from .assembly import analyse
from .components import inventory
from .decision import FAIL, show
from .evidence_check import decimal
from .fusion import MODELS
from .ground import Reading
from .obligations import OWNERS
from .planning import Planner
from .preview import Preview
from .review import BLOCK, decode, review_state
from .spec import FIELDS, TERM, Design, require
from .verifier import effects


def _evidence(item, span, option):
    k = item.field
    kind = item.basis or option
    value = item.value
    if k == "gap":
        require(kind in ("per side", "total"))
    result = dict(sentence=span.index, clause=span.quote, basis=kind)
    if item.offset is None:
        require(TERM.fullmatch(value) and kind == "equation")
    else:
        pos = item.offset
        require(span.quote[pos:].startswith(item.literal))
        result.update(absolute=span.start + pos, offset=pos, literal=item.literal, unit=item.unit)
        magnitude = Fraction(item.literal) * (10 if item.unit == "cm" else 1)
        if kind == "per side":
            magnitude *= 2
        if not item.basis:
            require(k == "gap")
            value = decimal(magnitude)
        require(Fraction(value) == magnitude)
    return dict(result, binding=value)


def build(sheet, index, proposals, option=None):
    """Compile the source with no vote on either dimensions or the fit convention."""
    f = sheet.family
    require(not sheet.issues and not sheet.missing and f == index["family"])
    required = (
        {"shaft", "key", "seat", "hub", "bearing"}
        if f == "spindle"
        else {"gear", "shaft", "key", "bearing", "clip"}
    )
    require(required <= {p["part"] for p in sheet.allocations})
    evidence = {}
    votes = []
    for field in FIELDS[f]:
        item = sheet.assignments[field]
        e = _evidence(item, sheet.spans[item.sentence - 1], option)
        e["owner"] = OWNERS[f][field]
        evidence[field] = e
        seen = [
            (b, i)
            for draft in proposals
            if draft.family == f
            for k, b, i in draft.facts
            if k == field
        ]
        accepted = (e["binding"], item.sentence)
        votes.append(
            dict(
                field=field,
                source="component requirements",
                support=seen.count(accepted),
                candidates=len(set(seen + [accepted])),
            )
        )
    plan = Reading(
        f, sheet.spans, tuple((k, e["binding"], e["sentence"]) for k, e in evidence.items())
    )
    nominal = geometry.inspect_design(Design.parse(plan.output()))
    rows = []
    for p in plan.spans:
        bindings = [
            dict(field=k, binding=b, component=OWNERS[f][k])
            for k, b, i in plan.facts
            if i == p.index
        ]
        rows.append(
            dict(
                quote=p.quote,
                kind="assignment" if bindings else "context",
                interpretation=["component requirements"],
                bindings=bindings,
                counts=[
                    a
                    for a in sheet.allocations
                    if a["sentence"] == p.index and a["total"] is not None
                ],
            )
        )
    graph = operations.graph(plan, evidence, rows)
    mentions.demands(plan, graph)
    graph.update(
        allocations=list(sheet.allocations),
        reconciliation=votes,
        edit_effects=effects(graph),
        typed_fields=list(evidence),
        fit_basis=dict(
            basis=evidence["gap"]["basis"],
            source="owned clause",
            sentence=evidence["gap"]["sentence"],
        ),
    )
    out = show(plan, evidence, "source component and dimension checks")
    out.update(coverage=graph, selected="component requirements", inventory=index, nominal=nominal)
    return out


class Structured(Planner):
    """Only add a decision when the component and measurement proofs both succeed."""

    def start(self, text, inventories, reviews, revision="new"):
        self.pending = self.choice = None
        try:
            require(type(revision) is str and 0 < len(revision) <= 256)
            require(type(inventories) is dict and type(reviews) is dict)
            body, checks = assertions.split(text)
            drafts = [inventories[m] for m in MODELS if m in inventories]
            index = inventory(body, drafts)
        except FAIL:
            return super().start(text, inventories, reviews, revision)
        original = super().start(text, inventories, reviews, revision)
        if (
            original["status"] != "hold"
            or checks
            or index["family"] not in ("spindle", "transmission")
        ):
            return dict(original, inventory=index)
        self.pending = self.choice = None
        result = dict(original, inventory=index)
        try:
            sheet = analyse(body)
            result["structure"] = sheet.summary()
            require(not sheet.issues and not sheet.missing)
            require(sum(review_state(x) in BLOCK for x in reviews.values()) < 2)
            requirements.check_ownership(sheet.family, sheet.spans)
            proposals = [decode(x) for x in drafts]
            gap = sheet.assignments["gap"]
            if gap.basis:
                return build(sheet, index, proposals)
            measurement = basis.Measurement("gap", gap.sentence, gap.literal + " " + gap.unit)
            options = {opt: build(sheet, index, proposals, opt) for opt in measurement.readings()}
            self.choice = basis.ask(sheet.family, sheet.spans, measurement, options, revision)
            return copy.deepcopy(self.choice.question)
        except FAIL:
            self.pending = self.choice = None
            return result


class Workbench(Preview):
    reader_type = Structured
    version = "FCL/0.22 supervised preview"


if __name__ == "__main__":
    session = Workbench()
    for line in sys.stdin:
        print(json.dumps(session.request(line), allow_nan=False), flush=True)
