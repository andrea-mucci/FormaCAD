"""Supervised FCL/0.21. Find open requirements before attempting CAD."""

import copy
import json
import re
import sys
from fractions import Fraction

from . import assertions, basis, clarify, geometry, requirements
from .decision import FAIL, render
from .evidence_check import decimal
from .ground import Reading
from .intent import project, source_for
from .interpretation import Interpreter
from .obligations import Issue
from .preview import Preview
from .projection import Projection
from .resolution import prove_binding, validate
from .review import BLOCK, hold, review_state
from .scope import pattern_scope
from .spec import FIELDS, UNITS, require
from .verifier import Semantic, certify


class MeasuredProjection(Projection):
    """Emit one canonical clause per original span, preserving all other text."""

    def compile(self, plan, option):
        self.plan = plan
        self.option = option
        return self.apply()

    def clause(self, p):
        slots = self.plan.literals.get(p.index)
        if slots:
            self.events[p.index].extend("owned measurement: " + s.field for s in slots)
            return " and ".join(s.render(self.family, self.option) for s in slots)
        s = super().clause(p)
        if self.family in ("transmission", "spindle") and not re.search(r"\d", s):
            # Keep each object and quantity. These are construction and
            # mounting predicates, scoped to non-dimensional descriptions.
            prior = s
            s = re.sub(r"^show (?:me )?", "design ", s)
            s = re.sub(
                r"\band (?:include|show|fit) (?:the )?(?=(?:split |bearing |both journals))",
                "and ",
                s,
            )
            s = re.sub(
                r"\b(?:secured|held|locked) (?:by|with) (?:a )?square key\b",
                "keyed with a square key",
                s,
            )
            if self.family == "spindle":
                s = re.sub(r"\bshaft journals\b", "journals", s)
                s = re.sub(
                    r"\b(?:a )?separate bearing envelope (?=for each journal)",
                    "a bearing envelope ",
                    s,
                )
            else:
                s = re.sub(
                    r"\b(?:secured|attached) to (?:the )?parallel shafts by square keys\b",
                    "keyed to parallel shafts with square keys",
                    s,
                )
                s = re.sub(
                    r"\bmounted on parallel shafts with square keys\b",
                    "keyed to parallel shafts with square keys",
                    s,
                )
                s = re.sub(r"\bsquare keys securing the gears\b", "square keys", s)
            if s != prior:
                self.events[p.index].append("assembly predicates")
        return s

    def verify(self, out):
        result = self.restore(out)
        for i, slot in ((i, s) for i, slots in self.plan.literals.items() for s in slots):
            e = result["evidence"][slot.field]
            require(e["sentence"] == i)
            expected = slot.value
            if slot.field == "gap":
                convention = slot.convention or self.option
                if not slot.convention and convention == "per side":
                    expected = decimal(2 * Fraction(expected))
                require((e["basis"] == "per side") == (convention == "per side"))
                result["coverage"]["fit_basis"] = dict(
                    basis=convention, source="owned clause", sentence=i
                )
            require(e["binding"] == expected)
        result["selected"] = "owned measurements"
        return result


class Planner(Interpreter):
    """An incomplete source inventory may explain a hold but never authorize a design."""

    def _omission(self, text, plan, revision):
        """One proven gap in a fully typed list. Never treat a failed parse as absence."""
        f = plan.family
        parsed = project(f, text)
        spans, parts, bindings = parsed
        require(not parts[0].claims and not re.search(r"\d", spans[0].quote))
        require(all(p.claims for p in parts[1:]))
        (missing,) = set(FIELDS[f]) - bindings.keys()
        require(UNITS[missing] == "mm" and missing != "gap")
        require(plan.fields[missing]["state"] in ("mention only", "no source"))
        # No numerical defaults. Enforce the usual owner, graph, constraints
        # and fit policy on every supplied value before exposing a question.
        source = source_for(f, *parsed)
        facts = tuple((k, *bindings[k]) for k in FIELDS[f] if k in bindings)
        view = Reading(f, source.spans, facts, missing)
        evidence = {k: prove_binding(f, k, v, source.spans[i - 1]) for k, v, i in facts}
        ledger, receipt = validate(source, view, evidence, "typed omission")
        receipt["allocations"] = requirements.check_ownership(f, spans)
        hint = geometry.guidance(ledger.plan)
        result = render(self, ledger, text, revision, "one absent dimension")
        question = clarify.question(ledger.plan, result)
        require(set(question["affected"]) == set(hint["affected"]))
        self.receipt = receipt
        question["question"] += " " + hint["hint"]
        question.update(
            coverage=receipt,
            operation=plan.fields[missing]["operation"],
            unit=UNITS[missing],
            guidance=hint,
            revision=revision,
            selected="typed omission",
        )
        return self._checked_fit(certify(question, parsed))

    def start(self, text, inventories, reviews, revision="new"):
        self.choice = self.pending = None
        try:
            require(type(revision) is str and 0 < len(revision) <= 256)
            require(type(inventories) is dict and type(reviews) is dict)
            body, checks = assertions.split(text)
            plan = requirements.inspect(body)
        except FAIL:
            return super().start(text, inventories, reviews, revision)

        try:
            requirements.check_ownership(plan.family, plan.spans)
        except FAIL as exc:
            if isinstance(exc, Issue):
                reason, index = exc.category, exc.sentence
            else:
                reason, index = "component allocation", None
            return dict(hold(reason), requirements=plan.summary(), sentence=index)
        pending = plan.unresolved
        gap = [s for s in pending if s["field"] == "gap"]
        if gap:
            original = hold("unresolved clearance convention")
        else:
            original = super().start(text, inventories, reviews, revision)
            if original["status"] != "hold":
                return copy.deepcopy(original) if original["status"] == "ask" else original
        try:
            require(not checks and not plan.problems and len(pending) == len(gap) <= 1)
            require(sum(review_state(x) in BLOCK for x in reviews.values()) < 2)
            pattern_scope(body)
            if not pending and not inventories and not reviews:
                try:
                    question = self._omission(body, plan, revision)
                    if question["status"] == "ask":
                        return copy.deepcopy(question)
                except FAIL:
                    self.pending = None
            require(plan.literals)
            drafts = {m: x for m, x in inventories.items() if m > 0}

            def read(option=None):
                mapping = MeasuredProjection(plan.family, plan.spans)
                normalized = mapping.compile(plan, option)
                result = Semantic().start(normalized, drafts, reviews, revision)
                out = mapping.verify(result)
                if "gap" in out["evidence"] and "fit_basis" not in out["coverage"]:
                    require(self._checked_fit(out)["status"] == "advisory")
                return out

            if not gap:
                return read()
            (i,) = gap[0]["sources"]
            (slot,) = (s for s in plan.literals[i] if s.field == "gap")
            require(slot.field == "gap" and not slot.convention)
            measurement = basis.Measurement("gap", i, slot.quantity)
            alternatives = {opt: read(opt) for opt in measurement.readings()}
            self.choice = basis.ask(plan.family, plan.spans, measurement, alternatives, revision)
            return copy.deepcopy(self.choice.question)
        except FAIL:
            self.pending = self.choice = None
            return dict(original, requirements=plan.summary())

    def answer(self, key, reply, inventories, reviews, revision="new"):
        if self.pending and (inventories != {} or reviews != {}):
            self.pending = self.choice = None
            return hold("new evidence requires a new request")
        return super().answer(key, reply, inventories, reviews, revision)


class Workbench(Preview):
    reader_type = Planner
    version = "FCL/0.21 supervised preview"


if __name__ == "__main__":
    session = Workbench()
    for line in sys.stdin:
        print(json.dumps(session.request(line), allow_nan=False), flush=True)
