"""Read-only feature-reference review. Never select by plausibility or recency."""

import copy
import json
import secrets
import sys

from . import dimensions, followup, formula_claims, relations
from .console import unique
from .decision import FAIL
from .spec import require


def _label(family, k):
    if k == "face" and family == "spindle":
        return "hub axial width"
    if k == "gap":
        return "total diametral and keyway clearance"
    return relations._NAMES[k]


def _trial(book, text, ref, edge):
    updated = followup._assign(book, ref.target, edge.binding, ref.sentence)
    out = dimensions._result(updated, text)
    rows = followup._rows(out)
    require(not out["question"] and not out["unresolved_sentences"])
    require(all("suggestion" in r for r in rows.values()))
    require(rows[ref.target]["equation"] == edge.record())
    return out


def _question(book, text, ref, before):
    if book.warnings or book.unexplained or dimensions._SCOPE.search(text):
        return
    k = ref.target
    if k in book.withheld or book.claims[k]:
        return
    affected = None
    options = []
    for edge in ref.edges:
        after = _trial(book, text, ref, edge)
        rows = followup._rows(after)
        branch = [x for x, r in rows.items() if x != k and k in r.get("path", ())]
        require(affected is None or affected == branch)
        affected = branch
        for x, r in followup._rows(before).items():
            if x != k and x not in branch:
                require(rows[x] == r)
            else:
                require("suggestion" not in r)
        source = rows[edge.source]
        options.append(
            dict(
                source=edge.source,
                owner=source["owner"],
                sentence=source["sentence"],
                binding=edge.binding,
                equation=edge.record(),
                label=_label(book.family, edge.source),
            )
        )
    first, second = options
    return dict(
        field=k,
        owner=rows[k]["owner"],
        kind="reference",
        unit="mm",
        sentence=ref.sentence,
        options=options,
        affected=affected,
        prompt=f"Which measurement should drive the {_label(book.family, k)} in sentence {ref.sentence}, the {first['label']} or the {second['label']}?",
    )


def _initial(book, text, refs):
    if not refs:
        out = followup._present(book, text, dimensions._result(book, text), [])
        for w in out["warnings"]:
            if w["reason"] in ("unsupported formula", "unresolved relationship"):
                w["request"] = (
                    "Restate the relationship with the target, operation, units and named source. A single number would lose the dependency."
                )
        return out
    # Block the entire branch, including any apparently independent literal
    # for the same target. Keep the unmodified ledger for both trials.
    blocked = copy.copy(book)
    blocked.withheld = book.withheld | {r.target for r in refs}
    out = dimensions._result(blocked, text)
    out["question"] = None
    out["open_fields"] = [r["field"] for r in out["fields"] if "suggestion" not in r]
    if len(refs) == 1:
        try:
            out["question"] = _question(book, text, refs[0], out)
        except FAIL:
            pass
    out["unresolved_sentences"] = sorted(
        set(out["unresolved_sentences"]) | {r.sentence for r in refs}
    )
    if not out["question"]:
        for r in refs:
            out["warnings"].append(
                dict(
                    sentence=r.sentence,
                    reason="unresolved reference",
                    request=f"Name the driving measurement for the {_label(book.family, r.target)} and restate its full relationship.",
                )
            )
    return out


def review(text):
    """No session token, program, model inference, CAD execution or approval."""
    book, refs = formula_claims.collect(text)
    return _initial(book, text, refs)


class Session(followup.Session):
    def __init__(self):
        super().__init__()
        self._reference = None

    def start(self, text):
        self._pending = self._reference = None
        book, refs = formula_claims.collect(text)
        out = _initial(book, text, refs)
        if q := out["question"]:
            q["token"] = secrets.token_urlsafe(24)
            if refs:
                self._reference = (book, text, refs[0], copy.deepcopy(out))
            else:
                self._pending = (book, text, copy.deepcopy(out), [])
        return out

    def reply(self, answer):
        pending, self._reference = self._reference, None
        if not pending:
            return super().reply(answer)
        book, text, ref, before = pending
        q = before["question"]
        require(type(answer) is dict and answer.keys() == {"token", "revision", "field", "source"})
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == q["token"] and answer["revision"] == before["revision"])
        require(answer["field"] == ref.target)
        choices = [e for e in ref.edges if e.source == answer["source"]]
        require(len(choices) == 1)
        edge = choices[0]
        result = _trial(book, text, ref, edge)
        record = dict(
            field=ref.target,
            source=edge.source,
            binding=edge.binding,
            sentence=ref.sentence,
            turn=2,
        )
        return followup._present(book, text, result, [record])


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
