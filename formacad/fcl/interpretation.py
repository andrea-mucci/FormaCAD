"""Supervised reader with independently checkable count and basis obligations."""

from . import assertions, basis, fit_policy
from .decision import FAIL
from .ground import segment
from .projection import Projection, family_of
from .review import BLOCK, hold, review_state
from .scope import pattern_scope
from .spec import require
from .verifier import Semantic


class Interpreter(Semantic):
    choice = None

    def _checked_fit(self, result):
        if result["status"] != "hold" and "gap" in result.get("evidence", {}):
            try:
                result["coverage"]["fit_basis"] = fit_policy.proof(result)
            except FAIL:
                self.choice = self.pending = None
                e = result["evidence"]["gap"]
                return dict(
                    hold("unverified clearance basis"),
                    unresolved=dict(index=e["sentence"], quote=e["clause"]),
                    next="Restate the bore and keyway clearance as total or per side in a new request.",
                )
        return result

    def start(self, text, inventories, reviews, revision="new"):
        return self._checked_fit(self._start(text, inventories, reviews, revision))

    def _start(self, text, inventories, reviews, revision):
        self.choice = self.pending = None
        original = None
        try:
            require(type(revision) is str and 0 < len(revision) <= 256)
            require(type(inventories) is dict and type(reviews) is dict)
            body, checks = assertions.split(text)
            spans = tuple(segment(body))
            ambiguous = list(basis.unspecified(spans))
            if not ambiguous:
                original = super().start(text, inventories, reviews, revision)
                if original["status"] != "hold":
                    family = original["coverage"]["family"]
                    if family in ("spindle", "transmission"):
                        proof = Projection(family, spans)
                        for p in spans:
                            proof.distribution(p.index, p.quote.lower())
                        if proof.allocations:
                            proof.check_distribution()
                            original["coverage"]["allocations"] = list(proof.allocations.values())
                    return original
                if checks:
                    return original
            require(not checks and len(ambiguous) <= 1)
            require(sum(review_state(x) in BLOCK for x in reviews.values()) < 2)
            pattern_scope(body)
            family = family_of(body)
            # Pointers refer to the unmodified measurement index. Only use
            # original sentence citations on a projected request.
            drafts = {m: x for m, x in inventories.items() if m > 0}

            def read(choice=None):
                mapping = Projection(family, spans)
                normalized = mapping.apply(choice)
                result = Semantic().start(normalized, drafts, reviews, revision)
                return mapping.restore(result)

            if not ambiguous:
                return read()
            (measurement,) = ambiguous
            options = {
                name: read((measurement.index, clause))
                for name, clause in measurement.readings().items()
            }
            self.choice = basis.ask(family, spans, measurement, options, revision)
            return self.choice.question.copy()
        except FAIL:
            self.pending = self.choice = None
            if original is not None and original["status"] == "hold":
                return original
            return hold("unproved measurement or operation")

    def answer(self, key, reply, inventories, reviews, revision="new"):
        choice, self.choice = self.choice, None
        if not choice:
            return self._checked_fit(super().answer(key, reply, inventories, reviews, revision))
        try:
            require(inventories == {} and reviews == {})
            return self._checked_fit(basis.answer(choice, key, revision, reply))
        except FAIL:
            return hold("invalid or stale measurement choice")
