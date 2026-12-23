"""Local comparators. No hidden checks, expected values, or model calls.

The development inventory is the retrieval bank, excluding the current request
by visible prefix. Edit retrieval never sees later turns. The FCL adapter is
isolated outside the M1 package and reads only the visible gear-pair request.
"""

from collections import Counter
import copy
from math import sqrt
import re

from formacad.assist.evidence import extract
from scripts.m1_cases import read


def refuse():
    return dict(
        status="refused",
        questions=[],
        declined=True,
        exported=False,
        approved=False,
        design=False,
        shapes={},
    )


def examples(folder):
    """Only original synthetic development requests and their source-bound designs."""
    requests = read(folder / "development.jsonl")
    keys = {r["id"]: r["drafts"] for r in read(folder / "oracles" / "development.jsonl")}
    bank = []
    for row in requests:
        if row["author"] != "synthetic":
            raise ValueError("the retrieval bank is restricted to synthetic development examples")
        drafts = keys[row["id"]]
        if drafts:
            bank.append({"turns": row["turns"], "drafts": drafts})
    return bank


def _vector(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    counts = Counter(words)
    length = sqrt(sum(x * x for x in counts.values())) or 1
    return {word: n / length for word, n in counts.items()}


def nearest(row, examples, turn=1):
    """Maximise bag-of-words cosine, replace numbers by source position.

    Ties prefer a matching number count, then the earliest example. Missing
    source slots retain defaults explicitly. Never supply the test answer or
    repair a measurement via an expected outcome.
    """
    if type(turn) is not int or not 1 <= turn <= len(row["turns"]):
        raise ValueError("invalid turn")
    request = " ".join(row["turns"][:turn])
    target = _vector(request)
    facts = extract(request)["numbers"]
    options = []
    for i, example in enumerate(examples):
        prefix = " ".join(example["turns"][:turn])
        if prefix == request:
            continue
        vector = _vector(prefix)
        score = sum(w * target.get(k, 0) for k, w in vector.items())
        delta = abs(len(facts) - len(extract(prefix)["numbers"]))
        options.append((score, -delta, -i))
    if not options:
        raise ValueError("no other development example")
    pos = -max(options)[2]
    selected = examples[pos]["drafts"][:turn][-1]
    draft = copy.deepcopy(selected)
    draft["assumptions"] = ["Geometry and parameter roles are copied from a development example."]
    draft["bindings"] = {}
    for raw_id, parameter in selected["bindings"].items():
        index = int(raw_id)
        if index > len(facts):
            draft["assumptions"].append(f"Retained example value for {parameter}.")
            continue
        draft["params"][parameter]["value"] = (
            facts[index - 1]["value"].replace("−", "-").lstrip("+")
        )
        draft["bindings"][raw_id] = parameter
    draft["unused"] = [
        {"id": n["id"], "reason": "No current source slot in selected example."}
        for n in facts
        if str(n["id"]) not in draft["bindings"]
    ]
    draft["requirements"] = [
        {"id": "request", "text": request, "numbers": sorted(map(int, draft["bindings"]))}
    ]
    return draft


def fcl(row):
    """Run once on a plain gear pair ordered by the caller. Never infer replies."""
    from formacad.fcl.kernel import gears
    from formacad.fcl.spec import Design, FIELDS
    from formacad.fcl.worksheet_review import review

    result = refuse() | {"status": "held", "declined": False}
    view = review(row["turns"][0], two_gears=True)
    if view["question"]:
        return result | {"status": "question", "questions": [view["question"]["prompt"]]}
    if view["family"] != "gears" or any(
        view.get(k) for k in ("open_fields", "warnings", "unresolved_sentences")
    ):
        return result
    terms = {item["field"]: item["suggestion"] for item in view["fields"] if "suggestion" in item}
    if set(terms) != set(FIELDS["gears"]):
        return result
    design = Design("gears", tuple((k, terms[k]) for k in FIELDS["gears"]))
    bodies = gears.build(design.resolve())
    names = ("driver", "inputshaft", "driven", "outputshaft")
    return result | {
        "status": "draft",
        "design": True,
        "shapes": dict(zip(names, bodies, strict=True)),
    }
