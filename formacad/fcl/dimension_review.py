"""One private conversation per instance. Accept a structured answer once.

The client receives copies. A pending question is invalidated on a new
request or any attempted reply. No model or CAD program is launched.
"""

import copy
import json
import secrets
import sys
from fractions import Fraction

from .console import unique
from .decision import FAIL
from .dimensions import _collect, _result
from .evidence_check import decimal
from .spec import digest, literal, require


class Session:
    def __init__(self):
        self._pending = None

    def start(self, text):
        self._pending = None
        ledger = _collect(text)
        result = _result(ledger, text)
        if question := result["question"]:
            question["token"] = secrets.token_urlsafe(24)
            self._pending = (text, ledger, copy.deepcopy(question))
        return result

    def reply(self, answer):
        pending, self._pending = self._pending, None
        require(pending is not None)
        text, ledger, q = pending
        require(
            type(answer) is dict
            and answer.keys() == {"token", "revision", "field", "value", "unit"}
        )
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == q["token"] and answer["revision"] == digest(text))
        require(answer["field"] == q["field"] and answer["unit"] in ("mm", "cm"))
        amount = Fraction(literal(answer["value"])) * (10 if answer["unit"] == "cm" else 1)
        mm = literal(decimal(amount))
        require(not q["choices"] or mm in q["choices"])
        require(Fraction(q["limits"]["minimum"]) <= amount <= Fraction(q["limits"]["maximum"]))
        result = _result(ledger, text, (q["field"], mm))
        result["confirmation"] = dict(
            field=q["field"],
            value=answer["value"],
            unit=answer["unit"],
            sentence=len(ledger.spans) + 1,
            turn=2,
            supersedes=q["claims"],
        )
        return result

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
