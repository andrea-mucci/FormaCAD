"""Opt-in partial worksheet for a single externally meshing keyed spur pair."""

import copy
import json
import secrets

from . import conversation, requirement_sheet, restatement_review, scope_ledger
from .decision import FAIL
from .ground import segment
from .spec import digest, require
from .transmission import FAMILY, ROLES


class Session(restatement_review.Session):
    """Keep local citations when joint verification fails. Never approve CAD."""

    def _clear(self):
        super()._clear()
        self._source = None
        self._sheet = None
        self._declined = []

    def _start(self, text):
        before = super()._start(text)
        if (
            not self._reader._closed
            or not self._reader._clarify
            or conversation._family(text) != FAMILY
        ):
            return before
        spans = segment(text)
        if any(requirement_sheet.incompatible(span) for span in spans):
            self._clear()
            before = self._reader._hold(
                before,
                "Check the stage, shaft arrangement, fit surfaces and direction before proceeding.",
            )
            for key in ("measurements", "independent", "restatement_questions"):
                before.pop(key, None)
        elif (
            before["question"]
            or before.get("component_proof")
            or not set(ROLES) <= set(before["open_fields"])
        ):
            return before
        rows = requirement_sheet.collect(spans)
        self._source = text
        self._sheet = [row.display(spans) for row in rows]
        try:
            prompts, trial = requirement_sheet.bind(text, rows, before)
        except FAIL:
            # Information only. Do not issue a question about a candidate
            # application, role or restatement when any clause is uncovered.
            self._reader._reset()
            problems = {row.span.index for row in rows if row.issue}
            blocked = {r["field"] for r in before["fields"] if r.get("sentence") in problems}
            held = scope_ledger.withhold(before, {*ROLES, "gap", *blocked})
            if "unbound" in held:
                held["unbound"] = [
                    r for r in held["unbound"] if r["clause"]["index"] not in problems
                ]
            unresolved = set(held["unresolved_sentences"])
            for row in rows:
                if row.issue:
                    unresolved.add(row.span.index)
                    held["warnings"].append(
                        dict(
                            sentence=row.span.index,
                            reason="Review this clause separately.",
                        )
                    )
            held["unresolved_sentences"] = sorted(unresolved)
            # Re-entering the same text must not revive an old edit (A → B → A).
            held["revision"] = digest(held["revision"] + secrets.token_urlsafe(24))
            return self._publish(held)
        self._initial = before
        self._trial = trial
        self._pending = [restatement_review._prompt(change, spans) for change in prompts]
        return self._ask() if self._pending else self._resume()

    def _publish(self, view):
        view = super()._publish(view)
        if self._sheet is not None:
            view["worksheet"] = copy.deepcopy(self._sheet)
        if self._declined:
            view["declined"] = list(self._declined)
            for i in self._declined:
                view["warnings"].append(
                    dict(sentence=i, reason="Revise this clause before continuing.")
                )
            view["unresolved_sentences"] = sorted(
                set(view["unresolved_sentences"]) | set(self._declined)
            )
        if self._sheet is not None or self._declined:
            view["revision"] = digest(
                json.dumps([view["revision"], self._declined, self._sheet], sort_keys=True)
            )
            self._issued = copy.deepcopy(view)
        return view

    def _ask(self):
        if self._pending:
            return super()._ask()
        require(self._declined)
        return self._publish(scope_ledger.withhold(self._initial, set()))

    def _restate(self, answer):
        # A refusal vetoes joint execution immediately. Still let the user
        # record the meaning of the *other* clauses in the original order
        # or any permutation, without asking the refused question again.
        if type(answer["value"]) is str and answer["value"] == "revise":
            (q,) = [item for item in self._pending if item["field"] == answer["field"]]
            require(q["token"] == answer["token"])
            self._pending.remove(q)
            self._declined.append(q["sentence"])
            self._trial = None
            self._reader._reset()
            return self._ask()
        result = super()._restate(answer)
        if self._declined:
            self._receipts[-1]["turn"] += len(self._declined)
            return self._ask()
        return result

    def _resume(self):
        if self._declined:
            return self._ask()
        return super()._resume()

    def reply(self, answer):
        if not self._issued or not self._issued["question"]:
            self._clear()
            raise ValueError("no open question")
        return super().reply(answer)

    def revise_clause(self, *, revision, sentence, quote, replacement):
        """Start a new review after an explicit single-clause source edit.

        Only stalled, unanswered sheets may be edited. Re-run the entire
        reader, including ownership and safety checks. No token, decision or
        executable state carries across. Offsets refer to the new revision.
        """
        try:
            old = self._issued
            require(self._sheet and old and not old["question"] and not self._receipts)
            require(type(revision) is str and revision == old["revision"])
            require(type(sentence) is int and 1 <= sentence <= len(self._sheet))
            row = self._sheet[sentence - 1]
            require(row["issue"] in ("unread", "conflict"))
            span = row["clause"]
            require(type(quote) is str and quote == span["quote"])
            (new,) = segment(replacement)
            require(new.quote == replacement and replacement != quote)
            text = self._source[: span["start"]] + replacement + self._source[span["end"] :]
            spans = segment(text)
            expected = [item["clause"]["quote"] for item in self._sheet]
            expected[sentence - 1] = replacement
            require([s.quote for s in spans] == expected)
            require(conversation._family(text) == FAMILY)
            updated = self.start(text)
            require(
                not updated.get("component_proof") and set(ROLES) <= set(updated["open_fields"])
            )
            current = {r["field"]: r for r in updated["fields"]}
            for previous in old["fields"]:
                if "suggestion" in previous and previous["sentence"] != sentence:
                    fresh = current[previous["field"]]
                    for key in (
                        "suggestion",
                        "sentence",
                        "assignment",
                        "resolved_mm",
                        "path",
                        "unit",
                    ):
                        require(fresh.get(key) == previous.get(key))
            return updated
        except Exception:
            self._clear()
            raise

    def stage(self, position):
        require(not self._declined)
        return super().stage(position)


def review(text, **options):
    view = Session(**options).start(text)
    for q in [
        view["question"],
        *view.get("independent", ()),
        *view.get("restatement_questions", ()),
    ]:
        if q:
            q.pop("token", None)
    return view
