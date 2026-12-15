"""Post-study diagnostic for shaft insertion length. Never modifies calibrated evidence.

Replay the same three raw predictions, confidence threshold and policy. Change
only the reviewer's interpretation of an explicit embedded length. No network
inference, parameter fitting, export or access to expected values during review.
"""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re

from formacad.data import private_io
from formacad.inspect import design_binding_review, design_relations
from formacad.models import design_text
from scripts import check_dialogue, dialogue_benchmark

_INSERTION = re.compile(
    r"length of (?:(?:each|the) )?bush(?:ing)? (?:inside|within) (?:the )?housing"
)
_SPAN = re.compile(r"(?:axial )?(?:(?:length|span) of (?:the )?housing|housing (?:length|span))")


def _dimension(clause):
    """Recognize one labelled length, with its unit, in either order."""
    if clause.count("<number>") != 1:
        return None
    pos = clause.index("<number>")
    if pos + 1 == len(clause) or clause[pos + 1] not in design_text.LENGTH_UNITS:
        return None
    if pos == 0:
        terms = clause[2:]
        if terms and terms[0] == "for":
            terms = terms[1:]
    elif pos + 2 == len(clause):
        terms = clause[:pos]
        if terms[-1] in {"=", ":", "of", "is"}:
            terms = terms[:-1]
    else:
        return None
    return " ".join(terms)


def distinguish_insertion(request):
    """Only mark insertion if the housing has a separately specified span."""
    insertion, span = [], []
    for start, end in design_binding_review._clauses(request.tokens):
        clause = request.tokens[start:end]
        label = _dimension(clause)
        if label and _INSERTION.fullmatch(label):
            insertion.append(start + clause.index("length"))
        if label and _SPAN.fullmatch(label):
            span.append(start)
    if len(insertion) != 1 or len(span) != 1:
        return request
    # Retain all numbers, positions and other words. Both downstream
    # checkers bind insertion to barrel height before looking at housing.
    tokens = list(request.tokens)
    tokens[insertion[0]] = "insertion"
    return replace(request, tokens=tuple(tokens))


def compare(previous, models, root):
    stats, _ = check_dialogue.recount(root, previous, models, relations=True)
    words = private_io.read_unique(models / "release.json")["vocab"]
    rows = private_io.read_unique(root / "evidence.json")
    totals = {k: Counter() for k in ("development", "fresh", "fresh_shaft")}
    for case, row in zip(dialogue_benchmark.panel(relations=True), rows, strict=True):
        query = design_text.parse(case.text, limit=192, bindings=True)
        changed = distinguish_insertion(query)
        before = check_dialogue.unpack(row["consensus"][0], case.target)
        after = before
        if changed != query:
            drafts = [check_dialogue.unpack(g, case.target) for g in row["network"]]
            after = design_relations.decide(changed, drafts, words, **stats["policy"])
        groups = ["fresh" if case.split == "fresh" else "development"]
        if case.split == "fresh" and case.family == "shaft" and case.target:
            groups.append("fresh_shaft")
        for group in groups:
            total = totals[group]
            total.update(
                requests=1,
                tokens=row["tokens"],
                unknown=row["unknown"],
                complete=int(bool(case.target)),
                relabelled=int(query != changed),
            )
            for stage, decision in (("locked", before), ("diagnostic", after)):
                total[stage + "_correct"] += int(
                    bool(decision.program and decision.program == case.target)
                )
                total[stage + "_wrong"] += int(
                    bool(decision.program and decision.program != case.target)
                )
            total["gained"] += int(before.program is None and after.program is not None)
            total["lost"] += int(before.program is not None and after.program is None)
    return dict(vocabulary=len(words), **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    print(json.dumps(compare(args.previous, args.models, args.root), sort_keys=True))


if __name__ == "__main__":
    main()
