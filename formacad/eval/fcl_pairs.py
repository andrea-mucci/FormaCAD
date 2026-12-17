"""Aggregate semantic contrasts from local JSON lines. No model or CAD execution.

Test the verifier in isolation with three identical constructed proposals.
This is intentionally separate from measuring interpreter recall and kernel validity.
Malformed data aborts the run. No prompt text is included in the output.
"""

import json
import sys
from collections import Counter

from formacad.fcl.console import unique
from formacad.fcl.fusion import MODELS
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, envelope, require, wire
from formacad.fcl.verifier import Semantic


def reference(row):
    require(type(row) is dict and set(row) == {"text", "line", "refs"})
    spans = segment(row["text"])
    d = Design.parse(row["line"])
    envelope(d)
    require(row["line"] == d.line)
    refs = row["refs"]
    require(
        type(refs) is dict and all(type(i) is int and 1 <= i <= len(spans) for i in refs.values())
    )
    return d, wire(d.family, dict(d.items), refs) + " end"


def outcome(text, draft, reference=None, reader=Semantic):
    decision = reader().start(text, dict.fromkeys(MODELS, draft), dict.fromkeys(MODELS, "complete"))
    require(decision["approved"] is False)
    if decision["status"] == "hold":
        return "held"
    if decision["status"] != "advisory":
        return "unexpected_question"
    if not reference or decision["line"] != reference["line"]:
        return "wrong"
    refs = {row["field"]: row["chain"][0]["index"] for row in decision["proof"]}
    return "exact" if refs == reference["refs"] else "wrong_citation"


def score(lines, reader=Semantic):
    result = {k: Counter() for k in ("operations", "relationships")}
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        pair = json.loads(raw, object_pairs_hook=unique)
        require(type(pair) is dict and set(pair) == {"a", "b"})
        a, b = pair["a"], pair["b"]
        first, draft = reference(a)
        if type(b) is str:
            segment(b)
            counter = result["operations"]
            second_text = b
            right = outcome(b, draft, reader=reader)
            expected = "held"
        else:
            second, alternate = reference(b)
            require(
                first.family == second.family
                and first.line != second.line
                and first.resolve() == second.resolve()
            )
            counter = result["relationships"]
            second_text = b["text"]
            right = outcome(second_text, alternate, b, reader=reader)
            expected = "exact"
            counter["swapped_" + outcome(a["text"], alternate, a, reader=reader)] += 1
            counter["swapped_" + outcome(second_text, draft, b, reader=reader)] += 1
        for text in (a["text"], second_text):
            require(text not in seen)
            seen.add(text)
        left = outcome(a["text"], draft, a, reader=reader)
        counter["a_" + left] += 1
        counter["b_" + right] += 1
        counter["pairs"] += 1
        counter["both"] += int(left == "exact" and right == expected)
    require(seen)
    return result


if __name__ == "__main__":
    try:
        import argparse

        from formacad.fcl.interpretation import Interpreter

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--preview", action="store_true", help="use the FCL/0.20 verifier")
        reader = Interpreter if parser.parse_args().preview else Semantic
        print(json.dumps(score(sys.stdin, reader), sort_keys=True))
    except (ValueError, TypeError, KeyError, RecursionError, AttributeError, ArithmeticError):
        sys.exit("The evaluation stopped due to invalid input. No partial score was published.")
