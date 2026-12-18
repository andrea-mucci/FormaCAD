"""Offline evaluation of frozen locator responses. Print aggregate counts only."""

import json
import sys
from collections import Counter

from formacad.eval.fcl_dimensions import _predictions
from formacad.eval.fcl_parametric import compare
from formacad.fcl import cited_math, cited_review, feature_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS, schema
from formacad.fcl.span_evidence import align, corroborate
from formacad.fcl.spec import TERM, Design, require


def _spans(row, labels, outputs):
    """Evaluate the extractor before and after the arithmetic gate."""
    text = row["text"]
    spans = segment(text)
    family = schema(text)
    design = Design.parse(row["line"])
    require(type(labels) is dict and labels.keys() == dict(design.items).keys())
    votes = corroborate(text, outputs)
    models = {m: align(text, outputs[m]) for m in MODELS}
    accepted = cited_math.verify(family, text, votes)
    result = Counter()
    for k, value in design.items:
        index = row["refs"][k]
        require(type(labels[k]) is list and len(labels[k]) == 2)
        target, source = labels[k]
        term = TERM.fullmatch(value)
        driver = term[1] if term else ""
        require(target and bool(source) == bool(driver))
        require(all(type(s) is str and s in spans[index - 1].quote for s in (target, source)))
        kind = "link" if term else "literal"
        result[kind + "s"] += 1
        exact = 0
        for model, claims in models.items():
            c = claims.get(k)
            if not c or family != design.family or c.sentence != index:
                continue
            result[model + "_target"] += 1
            if c.driver != driver:
                continue
            result[model + "_roles"] += 1
            if c.target.read(text) == target and (not driver or c.source.read(text) == source):
                result[model + "_labels"] += 1
                if model in votes.get(k, {}):
                    exact += 1
        if k not in votes:
            continue
        claim = next(iter(votes[k].values()))
        if k in accepted:
            right = family == design.family and claim.sentence == index and accepted[k][0] == value
            result[kind + ("_math" if right else "_wrong_math")] += 1
        if family != design.family or claim.sentence != index or claim.driver != driver:
            result[kind + "_wrong_role"] += 1
            continue
        result[kind + "_roles"] += 1
        result[kind + "_labels"] += int(exact >= 2)

    return result


def observe(text, outputs):
    records = {}
    for name, reader in (
        ("0.27", feature_review.review),
        ("rules", cited_review.review),
        ("0.28", lambda t: cited_review.review(t, outputs)),
    ):
        try:
            view = reader(text)
            require(view["approved"] is False and "line" not in view)
        except FAIL:
            view = None
        records[name] = view
    return records


def score(lines):
    totals = {k: Counter() for k in ("0.27", "rules", "0.28", "evidence", "paired", "vs_rules")}
    seen = set()
    for line in lines:
        require(type(line) is str and len(line) <= 65536)
        data = json.loads(line, object_pairs_hook=unique)
        require(
            type(data) is dict and data.keys() in ({"row", "outputs", "labels"}, {"row", "outputs"})
        )
        row, outputs = data["row"], data["outputs"]
        text = row["text"]
        segment(text)
        require(text not in seen)
        seen.add(text)
        complete = "line" in row
        require(complete == ("labels" in data))
        require(type(outputs) is dict and outputs.keys() == set(MODELS))
        require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
        records = observe(text, outputs)
        exact = {}
        for name, view in records.items():
            family, fields = _predictions(view) if view else (None, {})
            counts = compare(row, family, fields)
            counts["failures" if complete else "control_failures"] = int(not view)
            counts["questions" if complete else "control_questions"] = int(
                bool(view and view["question"])
            )
            totals[name].update(counts)
            if complete:
                exact[name] = bool(counts["complete"])
                if view:
                    for field in view["fields"]:
                        if "suggestion" in field:
                            sources = field.get("evidence", {})
                            kind = (
                                "rules" if "rules" in sources else "models" if sources else "legacy"
                            )
                            totals[name][kind + "_fields"] += 1
                    if not view["question"] and not view["unresolved_sentences"]:
                        totals[name]["clear_complete"] += counts["complete"]
                    totals[name]["full_but_wrong"] += int(
                        len(fields) == len(row["refs"]) and not counts["complete"]
                    )
        if complete:
            totals["evidence"].update(_spans(row, data["labels"], outputs))
            changes = {
                (True, True): "both",
                (False, True): "gain",
                (True, False): "loss",
                (False, False): "neither",
            }
            for arm, group in [("0.27", "paired"), ("rules", "vs_rules")]:
                totals[group][changes[(exact[arm], exact["0.28"])]] += 1
    require(seen)
    return totals


if __name__ == "__main__":
    print(json.dumps(score(sys.stdin), sort_keys=True))
